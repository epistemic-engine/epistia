//! Offline integration tests for `epistia-mcp` (all 5 tools + JSON-RPC stdio framing).
//! Zero network calls — uses deterministic mock embedder + scripted SystemOne-shaped judge.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use epistia::embed::Embedder;
use epistia::error::Result;
use epistia::judge::{
    state_sha256, Answer, AnswerValue, Gate, Judge, JudgeCaps, Judgement, QType, Questions,
    ReasonOpts, Usage,
};
use epistia::Epistia;
use epistia_mcp::protocol::{handle_request, serve_streams};
use epistia_mcp::tools::call_tool;
use epistia_mcp::McpState;
use serde_json::{json, Value};
use tokio::io::BufReader;

/// Deterministic bag-of-trigrams embedder that also counts batch calls (to assert D32 batching).
struct CountingEmbedder {
    dim: usize,
    calls: AtomicUsize,
}

impl CountingEmbedder {
    fn new(dim: usize) -> Self {
        Self { dim, calls: AtomicUsize::new(0) }
    }
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl Embedder for CountingEmbedder {
    fn model(&self) -> &str {
        "mock-embed"
    }
    fn dim(&self) -> usize {
        self.dim
    }
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(texts
            .iter()
            .map(|t| {
                let mut v = vec![0.0f32; self.dim];
                let lower = t.to_lowercase();
                for (i, b) in lower.bytes().enumerate() {
                    v[(b as usize + i * 7) % self.dim] += 1.0;
                }
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                for x in &mut v {
                    *x /= norm;
                }
                v
            })
            .collect())
    }
}

/// Scripted mock judge that emits real SystemOne-shaped `raw_request` & `raw_response`
/// so `decision` logging and `epistia_explain_uncertainty` exercise the exact production path.
#[derive(Clone)]
enum MockReply {
    Noul(f32),
    Choice(Vec<(String, f32)>),
}

type MockHandler = Box<dyn FnMut(&str, &str, Option<&[String]>) -> MockReply + Send>;

struct ScriptedJudge {
    /// Closure or rule list evaluated per question id/prompt.
    handler: Mutex<MockHandler>,
}

impl ScriptedJudge {
    fn new<F>(f: F) -> Self
    where
        F: FnMut(&str, &str, Option<&[String]>) -> MockReply + Send + 'static,
    {
        Self { handler: Mutex::new(Box::new(f)) }
    }
}

#[async_trait]
impl Judge for ScriptedJudge {
    fn model(&self) -> &str {
        "mock-kev"
    }
    async fn caps(&self) -> Result<JudgeCaps> {
        Ok(JudgeCaps {
            max_choice: 32,
            min_choice: 2,
            max_score: 10,
            min_score: 2,
            max_state_bytes: 32_768,
            max_batch: 20,
            max_questions: 64,
        })
    }
    async fn ask(&self, state: &Value, questions: &Questions, opts: &ReasonOpts) -> Result<Judgement> {
        let mut h = self.handler.lock().unwrap();
        let mut answers = BTreeMap::new();
        let mut raw_answers = serde_json::Map::new();

        for (qid, q) in questions.iter() {
            let (prompt, opt_names): (&str, Option<Vec<String>>) = match q {
                epistia::judge::Question::Noul { instructions, .. } => (instructions.as_str(), None),
                epistia::judge::Question::Choice { instructions, options } => (
                    instructions.as_str(),
                    Some(options.iter().map(|(k, _)| k.clone()).collect()),
                ),
                epistia::judge::Question::Score { instructions, .. } => (instructions.as_str(), None),
            };
            match (*h)(qid.as_str(), prompt, opt_names.as_deref()) {
                MockReply::Noul(p_true) => {
                    let val = p_true > 0.5;
                    let prob = if val { p_true } else { 1.0 - p_true };
                    let margin = (p_true - 0.5).abs();
                    let gate = if margin >= opts.margin { Gate::Accepted } else { Gate::BelowMargin };
                    let mut probs = BTreeMap::new();
                    probs.insert("true".to_string(), p_true);
                    probs.insert("false".to_string(), 1.0 - p_true);
                    answers.insert(
                        qid.clone(),
                        Answer {
                            qtype: QType::Noul,
                            value: AnswerValue::Bool(val),
                            probability: prob,
                            margin,
                            gate,
                            confidence: p_true.max(1.0 - p_true),
                            probabilities: probs,
                            legend: None,
                        },
                    );
                    raw_answers.insert(
                        qid.clone(),
                        json!({ "type": "noul", "noul": p_true }),
                    );
                }
                MockReply::Choice(dist) => {
                    let mut probs = BTreeMap::new();
                    let mut raw_probs = serde_json::Map::new();
                    for (k, v) in dist {
                        probs.insert(k.clone(), v);
                        raw_probs.insert(k, json!(v));
                    }
                    let mut ranked: Vec<(&String, &f32)> = probs.iter().collect();
                    ranked.sort_by(|a, b| b.1.total_cmp(a.1));
                    let winner = ranked.first().map(|x| x.0.clone()).unwrap_or_else(|| "none".into());
                    let p1 = ranked.first().map(|x| *x.1).unwrap_or(0.0);
                    let p2 = ranked.get(1).map(|x| *x.1).unwrap_or(0.0);
                    let margin = p1 - p2;
                    let gate = if margin >= opts.margin { Gate::Accepted } else { Gate::BelowMargin };
                    answers.insert(
                        qid.clone(),
                        Answer {
                            qtype: QType::Choice,
                            value: AnswerValue::Choice(winner.clone()),
                            probability: p1,
                            margin,
                            gate,
                            confidence: p1,
                            probabilities: probs,
                            legend: None,
                        },
                    );
                    raw_answers.insert(
                        qid.clone(),
                        json!({
                            "type": "choice",
                            "choice": winner,
                            "probabilities": raw_probs,
                            "confidence": p1,
                        }),
                    );
                }
            }
        }

        let raw_request = json!({ "state": state }).to_string();
        let raw_response = json!({ "answers": raw_answers }).to_string();
        Ok(Judgement {
            model: self.model().to_string(),
            answers,
            usage: Usage { input_tokens: 100, output_tokens: 0 },
            state_sha256: state_sha256(state),
            raw_request,
            raw_response,
            decision_id: None,
            duration_ms: 0,
            retried: false,
        })
    }
}

async fn test_epistia(
    embedder: Option<Arc<dyn Embedder>>,
    judge: Option<Arc<dyn Judge>>,
) -> McpState {
    let mut b = Epistia::builder().sqlite(":memory:").namespace("test-mem");
    if let Some(e) = embedder {
        b = b.embedder(e);
    }
    if let Some(j) = judge {
        b = b.judge(j);
    }
    let c = b.build().await.expect("build in-memory epistia");
    McpState::from_epistia("test", None, c)
}

#[tokio::test]
async fn protocol_handshake_and_stdio_framing() {
    let c = test_epistia(None, None).await;

    let input = [
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","clientInfo":{"name":"test"}}}"#,
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#,
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#,
        r#"not-valid-json"#,
        r#"{"jsonrpc":"2.0","id":4,"method":"unknown/method"}"#,
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"no_such_tool","arguments":{}}}"#,
    ]
    .join("\n")
        + "\n";

    let mut out = Vec::new();
    serve_streams(&c, BufReader::new(input.as_bytes()), &mut out)
        .await
        .expect("serve_streams");

    let text = String::from_utf8(out).unwrap();
    let lines: Vec<Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid json line"))
        .collect();

    // 7 input lines, 1 notification -> exactly 6 responses!
    assert_eq!(lines.len(), 6, "notification must produce no stdout line");

    // 1. initialize
    assert_eq!(lines[0]["id"], 1);
    assert_eq!(lines[0]["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(lines[0]["result"]["serverInfo"]["name"], "epistia-mcp");
    assert!(lines[0]["result"]["instructions"].as_str().unwrap().contains("50/50"));

    // 2. ping
    assert_eq!(lines[1]["id"], 2);
    assert_eq!(lines[1]["result"], json!({}));

    // 3. tools/list
    assert_eq!(lines[2]["id"], 3);
    let tools = lines[2]["result"]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        vec![
            "epistia_recall",
            "epistia_remember",
            "epistia_check_claim",
            "epistia_reason",
            "epistia_explain_uncertainty",
            "epistia_resolve",
            "epistia_workspace",
            "epistia_open_view",
            "epistia_ask",
            "epistia_layers",
            "epistia_briefing",
            "epistia_state",
            "epistia_ingest",
        ]
    );

    // 4. parse error
    assert_eq!(lines[3]["error"]["code"], -32700);

    // 5. unknown method
    assert_eq!(lines[4]["id"], 4);
    assert_eq!(lines[4]["error"]["code"], -32601);

    // 6. unknown tool -> MCP tool error envelope
    assert_eq!(lines[5]["id"], 5);
    assert_eq!(lines[5]["result"]["isError"], true);
}

#[tokio::test]
async fn remember_reuses_entities_batches_embeddings_and_recalls_bidirectional() {
    let embedder = Arc::new(CountingEmbedder::new(16));
    let c = test_epistia(Some(embedder.clone()), None).await;

    // Session 1: store Kev + Ollama + relation
    let r1 = call_tool(
        &c,
        "epistia_remember",
        json!({
            "source_uri": "mcp://session/1",
            "source_text": "Kev runs on Ollama at 192.0.2.29.",
            "nodes": [
                {"kind": "entity", "label": "Kev", "body": "System One decision model"},
                {"kind": "entity", "label": "Ollama", "body": "Local model server"}
            ],
            "edges": [
                {"src": "Kev", "rel_label": "runs_on", "rel_body": "hosted by", "dst": "Ollama"}
            ]
        }),
    )
    .await
    .expect("remember 1");

    assert_eq!(r1["nodes_created"], 2);
    assert_eq!(r1["nodes_reused"], 0);
    assert_eq!(r1["edges_proposed"], 1);
    assert_eq!(embedder.calls(), 1, "D32: all new nodes + relation embedded in 1 batch");

    // Session 2: reuse "kev" (different case!) with different body -> must NOT overwrite body!
    let r2 = call_tool(
        &c,
        "epistia_remember",
        json!({
            "source_uri": "mcp://session/2",
            "source_text": "Epistia uses Kev for entailment.",
            "nodes": [
                {"kind": "entity", "label": "kev", "body": "ATTEMPTED OVERWRITE"},
                {"kind": "entity", "label": "Epistia", "body": "Knowledge graph engine"}
            ],
            "edges": [
                {"src": "Epistia", "rel_label": "uses", "rel_body": "depends on", "dst": "Kev"}
            ]
        }),
    )
    .await
    .expect("remember 2");

    assert_eq!(r2["nodes_created"], 1);
    assert_eq!(r2["nodes_reused"], 1);
    assert_eq!(r2["edges_proposed"], 1);
    assert_eq!(embedder.calls(), 2, "D32: exactly 1 batch per remember call");

    // Verify original body preserved (Option 1: no silent mutation)
    let core = c.active_epistia().await;
    let kev_id = core.find_entity("Kev", None).await.unwrap().expect("Kev node id");
    let kev = core.store().get_node(core.namespace(), &kev_id).await.unwrap().expect("Kev node");
    assert_eq!(kev.body, "System One decision model");

    // Verify both provenance mentions exist on Kev
    let spans = core
        .store()
        .source_spans_for_nodes(core.namespace(), &[kev_id], 120)
        .await
        .unwrap();
    let uris: Vec<&str> = spans.iter().map(|s| s.uri.as_str()).collect();
    assert!(uris.contains(&"mcp://session/1"));
    assert!(uris.contains(&"mcp://session/2"));

    // Recall "Kev" with hops=1 -> must return BOTH incoming (Epistia->Kev) and outgoing (Kev->Ollama) edges
    let rec = call_tool(
        &c,
        "epistia_recall",
        json!({
            "query": "Kev",
            "mode": "hybrid",
            "hops": 1,
            "include_proposed": true
        }),
    )
    .await
    .expect("recall");

    let edges = rec["context_edges"].as_array().unwrap();
    assert_eq!(edges.len(), 2, "must include both incoming and outgoing edges");
    assert!(edges.iter().any(|e| e["src_label"] == "Kev" && e["dst_label"] == "Ollama"));
    assert!(edges.iter().any(|e| e["src_label"] == "Epistia" && e["dst_label"] == "Kev"));
}

#[tokio::test]
async fn remember_verify_runs_entailment_and_records_contradiction() {
    let judge = Arc::new(ScriptedJudge::new(|qid, prompt, _| {
        if prompt.contains("contradict") || qid == "contradict" {
            MockReply::Noul(0.92)
        } else {
            MockReply::Noul(0.91)
        }
    }));
    let c = test_epistia(None, Some(judge)).await;

    // 1. Add and confirm baseline edge
    let first = call_tool(
        &c,
        "epistia_remember",
        json!({
            "source_uri": "mcp://adr/001",
            "source_text": "AuthService uses Postgres for primary token storage.",
            "nodes": [
                {"kind": "entity", "label": "AuthService", "body": "Authentication microservice"},
                {"kind": "entity", "label": "Postgres", "body": "Relational database"}
            ],
            "edges": [
                {"src": "AuthService", "rel_label": "uses_db", "rel_body": "stores data in", "dst": "Postgres"}
            ],
            "verify": true
        }),
    )
    .await
    .expect("first remember");

    assert_eq!(first["verified"], true);
    assert_eq!(first["entailments"][0]["status"], "confirmed");
    assert_eq!(first["contradictions"].as_array().unwrap().len(), 0);

    // 2. Add a conflicting edge on the same endpoints with verify=true
    let second = call_tool(
        &c,
        "epistia_remember",
        json!({
            "source_uri": "mcp://adr/002",
            "source_text": "AuthService forbids Postgres due to latency constraints.",
            "nodes": [
                {"kind": "entity", "label": "AuthService", "body": "Authentication microservice"},
                {"kind": "entity", "label": "Postgres", "body": "Relational database"}
            ],
            "edges": [
                {"src": "AuthService", "rel_label": "forbids_db", "rel_body": "must not store data in", "dst": "Postgres"}
            ],
            "verify": true
        }),
    )
    .await
    .expect("second remember");

    let new_edge_id = second["edge_ids"][0].as_str().unwrap().to_string();
    let contrs = second["contradictions"].as_array().unwrap();
    assert_eq!(contrs.len(), 1, "P4 must detect and record contradiction against existing confirmed edge");
    assert_eq!(contrs[0]["contradicts"], true);

    // 3. Recall surfaces the contradiction
    let rec = call_tool(
        &c,
        "epistia_recall",
        json!({ "query": "AuthService", "mode": "text", "hops": 1 }),
    )
    .await
    .expect("recall");
    assert_eq!(rec["contradictions"].as_array().unwrap().len(), 1);

    // 4. Explain uncertainty on the conflicting edge motivates the conflict explicitly
    let exp = call_tool(
        &c,
        "epistia_explain_uncertainty",
        json!({ "edge_id": new_edge_id }),
    )
    .await
    .expect("explain edge");

    let reasons = exp["uncertainty_reasons"].as_array().unwrap();
    assert!(
        reasons.iter().any(|r| r.as_str().unwrap().to_lowercase().contains("contradiction")),
        "expected contradiction motivation in {reasons:?}"
    );
    assert_eq!(exp["contradictions"].as_array().unwrap().len(), 1);

    // 5. Resolve the contradiction -> no longer reported as an open contradiction
    let cid = contrs[0]["contradiction_id"].as_str().unwrap();
    let winner_id = first["edge_ids"][0].as_str().unwrap();
    call_tool(
        &c,
        "epistia_resolve",
        json!({
            "action": "resolve_contradiction",
            "contradiction_id": cid,
            "winner_edge_id": winner_id,
            "loser_status": "superseded",
            "reason": "Postgres remains primary store"
        }),
    )
    .await
    .expect("resolve contradiction");

    let exp_after = call_tool(
        &c,
        "epistia_explain_uncertainty",
        json!({ "edge_id": winner_id }),
    )
    .await
    .expect("explain winner after resolve");
    assert_eq!(exp_after["contradictions"].as_array().unwrap().len(), 0);
    assert_eq!(exp_after["resolved_contradictions"].as_array().unwrap().len(), 1);
    let rec_after = call_tool(
        &c,
        "epistia_recall",
        json!({ "query": "AuthService", "mode": "text", "hops": 1 }),
    )
    .await
    .expect("recall after resolve");
    assert_eq!(rec_after["contradictions"].as_array().unwrap().len(), 0);
}

#[tokio::test]
async fn check_claim_honest_uncertainty_and_d35_guard() {
    // Scripted judge: returns 0.91 for "supported", 0.52 (50/50!) for "uncertain", 0.08 for "refuted"
    let judge = Arc::new(ScriptedJudge::new(|_qid, prompt, _| {
        if prompt.contains("stores sessions") {
            MockReply::Noul(0.91)
        } else if prompt.contains("handles billing") {
            MockReply::Noul(0.52)
        } else if prompt.contains("runs COBOL") {
            MockReply::Noul(0.08)
        } else {
            MockReply::Noul(0.90)
        }
    }));
    let c = test_epistia(None, Some(judge)).await;

    call_tool(
        &c,
        "epistia_remember",
        json!({
            "source_uri": "mcp://notes/redis",
            "source_text": "Redis stores sessions in memory with a 30-minute TTL.",
            "nodes": [
                {"kind": "entity", "label": "Redis", "body": "In-memory cache that stores sessions"},
                {"kind": "entity", "label": "Sessions", "body": "User login sessions"}
            ],
            "edges": [
                {"src": "Redis", "rel_label": "stores", "rel_body": "persists temporarily", "dst": "Sessions"}
            ],
            "verify": true
        }),
    )
    .await
    .unwrap();

    // Case 1: High-margin true -> supported
    let sup = call_tool(&c, "epistia_check_claim", json!({ "claim": "Redis stores sessions" }))
        .await
        .unwrap();
    assert_eq!(sup["epistemic_status"], "supported");
    assert_eq!(sup["supported"], true);
    assert!(sup["motivation_hint"].is_null());

    // Case 2: 50/50 split -> uncertain, supported=null, motivation_hint present
    let unc = call_tool(&c, "epistia_check_claim", json!({ "claim": "Redis handles billing" }))
        .await
        .unwrap();
    assert_eq!(unc["epistemic_status"], "uncertain");
    assert!(unc["supported"].is_null(), "must NOT claim true/false when 50/50");
    assert!(unc["motivation_hint"].as_str().unwrap().contains("epistia_explain_uncertainty"));

    // Ask WHY it is uncertain!
    let decision_id = unc["decision_id"].as_str().unwrap();
    let exp = call_tool(&c, "epistia_explain_uncertainty", json!({ "decision_id": decision_id }))
        .await
        .unwrap();
    let reasons = exp["uncertainty_reasons"].as_array().unwrap();
    assert!(
        reasons.iter().any(|r| r.as_str().unwrap().contains("50/50")),
        "expected explicit 50/50 explanation in {reasons:?}"
    );

    // Case 3: High-margin false -> refuted
    let refut = call_tool(&c, "epistia_check_claim", json!({ "claim": "Redis runs COBOL" }))
        .await
        .unwrap();
    assert_eq!(refut["epistemic_status"], "refuted");
    assert_eq!(refut["supported"], false);

    // Case 4: Unknown topic -> no_evidence (never fabricated certainty)
    let none = call_tool(&c, "epistia_check_claim", json!({ "claim": "QuantumToaster uses plasma" }))
        .await
        .unwrap();
    assert_eq!(none["epistemic_status"], "no_evidence");
    assert!(none["supported"].is_null());

    // Case 5: D35 guard rejects quantified/negated claims via JSON-RPC tools/call
    let rpc = handle_request(
        &c,
        json!({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "epistia_check_claim",
                "arguments": { "claim": "No service uses Redis" }
            }
        }),
    )
    .await
    .unwrap();
    assert_eq!(rpc["result"]["isError"], true);
    assert!(
        rpc["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("D35")
    );
}

#[tokio::test]
async fn reason_and_explain_uncertainty_for_close_split_and_high_none() {
    // Switch judge behavior via a shared mode flag so we test both 50/50 split and high-none
    let mode = Arc::new(Mutex::new("split"));
    let mode_cl = mode.clone();
    let judge = Arc::new(ScriptedJudge::new(move |_qid, _prompt, options| {
        let opts = options.unwrap_or(&[]);
        let non_none: Vec<String> = opts.iter().filter(|o| o.as_str() != "none").cloned().collect();
        match *mode_cl.lock().unwrap() {
            "split" => {
                // Close 48/46 split between first two candidates
                let mut dist = Vec::new();
                if non_none.len() >= 2 {
                    dist.push((non_none[0].clone(), 0.48));
                    dist.push((non_none[1].clone(), 0.46));
                    dist.push(("none".to_string(), 0.06));
                } else {
                    dist.push(("none".to_string(), 0.50));
                }
                MockReply::Choice(dist)
            }
            "high_none" => {
                let mut dist = vec![("none".to_string(), 0.72)];
                if let Some(first) = non_none.first() {
                    dist.push((first.clone(), 0.18));
                }
                if let Some(second) = non_none.get(1) {
                    dist.push((second.clone(), 0.10));
                }
                MockReply::Choice(dist)
            }
            "sharp" => {
                let mut dist = Vec::new();
                if let Some(first) = non_none.first() {
                    dist.push((first.clone(), 0.92));
                }
                if let Some(second) = non_none.get(1) {
                    dist.push((second.clone(), 0.03)); // below 0.05 noise floor
                }
                dist.push(("none".to_string(), 0.05));
                MockReply::Choice(dist)
            }
            _ => MockReply::Noul(0.9),
        }
    }));

    let c = test_epistia(None, Some(judge)).await;
    call_tool(
        &c,
        "epistia_remember",
        json!({
            "source_uri": "mcp://arch/storage",
            "source_text": "Storage options for local cache: SQLite WAL or Postgres.",
            "nodes": [
                {"kind": "concept", "label": "SQLite WAL", "body": "Embedded storage option for local cache"},
                {"kind": "concept", "label": "Postgres", "body": "Server storage option for local cache"}
            ]
        }),
    )
    .await
    .unwrap();

    // Case A: Close runner-up split (0.48 vs 0.46) -> top_answers includes BOTH substantive candidates
    let split = call_tool(
        &c,
        "epistia_reason",
        json!({ "query": "storage option local cache" }),
    )
    .await
    .unwrap();
    assert_eq!(split["epistemic_status"], "uncertain");
    assert_eq!(split["gate"], "below_margin");
    let top_split = split["top_answers"].as_array().unwrap();
    assert_eq!(top_split.len(), 2, "both close candidates above 0.05 must be in top_answers");
    assert_eq!(top_split[0]["rank"], 1);
    assert_eq!(top_split[1]["rank"], 2);
    assert!(top_split[0]["body"].as_str().unwrap().contains("storage option"));
    assert!(top_split.iter().all(|a| a["id"] != "none"), "`none` stays in p_none, not top_answers");
    let did_split = split["decision_id"].as_str().unwrap();

    let exp_split = call_tool(
        &c,
        "epistia_explain_uncertainty",
        json!({ "decision_id": did_split }),
    )
    .await
    .unwrap();
    let reasons_split = exp_split["uncertainty_reasons"].as_array().unwrap();
    assert!(
        reasons_split.iter().any(|r| r.as_str().unwrap().contains("close runner-up")),
        "expected close runner-up motivation in {reasons_split:?}"
    );

    // Case B: High `none` mass (0.72) -> none_relevant + explain_uncertainty highlights `none`
    *mode.lock().unwrap() = "high_none";
    let none_res = call_tool(
        &c,
        "epistia_reason",
        json!({ "query": "storage option local cache" }),
    )
    .await
    .unwrap();
    assert_eq!(none_res["epistemic_status"], "none_relevant");
    assert_eq!(none_res["winner_id"], "none");
    let did_none = none_res["decision_id"].as_str().unwrap();

    let exp_none = call_tool(
        &c,
        "epistia_explain_uncertainty",
        json!({ "decision_id": did_none }),
    )
    .await
    .unwrap();
    let reasons_none = exp_none["uncertainty_reasons"].as_array().unwrap();
    assert!(
        reasons_none.iter().any(|r| r.as_str().unwrap().contains("'none'")),
        "expected high 'none' mass motivation in {reasons_none:?}"
    );

    // Case C: Sharp winner (0.92 vs 0.03) -> trailing noise below 0.05 filtered out of top_answers
    *mode.lock().unwrap() = "sharp";
    let sharp = call_tool(
        &c,
        "epistia_reason",
        json!({ "query": "storage option local cache" }),
    )
    .await
    .unwrap();
    assert_eq!(sharp["epistemic_status"], "confident");
    let top_sharp = sharp["top_answers"].as_array().unwrap();
    assert_eq!(top_sharp.len(), 1, "trailing candidate at 0.03 must be filtered by min_probability=0.05");
}

#[tokio::test]
async fn check_claim_scopes_contradictions_to_relevant_conflicts_only() {
    let judge = Arc::new(ScriptedJudge::new(|qid, prompt, _| {
        if qid.starts_with("conflict_") {
            // Only the SQLite claim is directly affected by the SQLite storage contradiction
            if prompt.contains("SQLite") && prompt.contains("persists in SQLite") {
                MockReply::Noul(0.95)
            } else {
                MockReply::Noul(0.05)
            }
        } else {
            MockReply::Noul(0.96)
        }
    }));
    let c = test_epistia(None, Some(judge)).await;

    // Baseline: Epistia persists in SQLite AND uses Kev
    call_tool(
        &c,
        "epistia_remember",
        json!({
            "source_uri": "mcp://arch/1",
            "source_text": "Epistia persists in SQLite and uses Kev as judge.",
            "nodes": [
                {"kind": "entity", "label": "Epistia", "body": "Graph engine"},
                {"kind": "entity", "label": "SQLite", "body": "Embedded DB"},
                {"kind": "entity", "label": "Kev", "body": "System One judge"}
            ],
            "edges": [
                {"src": "Epistia", "rel_label": "persists_in", "rel_body": "persists data in SQLite", "dst": "SQLite"},
                {"src": "Epistia", "rel_label": "uses_judge", "rel_body": "uses Kev as judge", "dst": "Kev"}
            ],
            "verify": true
        }),
    )
    .await
    .unwrap();

    // Introduce contradiction on Epistia <-> SQLite only
    call_tool(
        &c,
        "epistia_remember",
        json!({
            "source_uri": "mcp://arch/2",
            "source_text": "Epistia forbids SQLite storage.",
            "nodes": [
                {"kind": "entity", "label": "Epistia", "body": "Graph engine"},
                {"kind": "entity", "label": "SQLite", "body": "Embedded DB"}
            ],
            "edges": [
                {"src": "Epistia", "rel_label": "forbids_storage_in", "rel_body": "forbids SQLite storage", "dst": "SQLite"}
            ],
            "verify": true
        }),
    )
    .await
    .unwrap();

    // 1. Unrelated Kev claim must stay `supported` while listing the SQLite conflict under related_contradictions
    let kev_check = call_tool(
        &c,
        "epistia_check_claim",
        json!({ "claim": "Epistia uses Kev as judge", "hops": 1 }),
    )
    .await
    .unwrap();
    assert_eq!(kev_check["epistemic_status"], "supported");
    assert_eq!(kev_check["supported"], true);
    assert_eq!(kev_check["contradictions"].as_array().unwrap().len(), 0);
    assert_eq!(kev_check["related_contradictions"].as_array().unwrap().len(), 1);

    // 2. Direct SQLite claim must be `conflicting` with supported=null
    let sqlite_check = call_tool(
        &c,
        "epistia_check_claim",
        json!({ "claim": "Epistia persists in SQLite", "hops": 1 }),
    )
    .await
    .unwrap();
    assert_eq!(sqlite_check["epistemic_status"], "conflicting");
    assert!(sqlite_check["supported"].is_null());
    assert_eq!(sqlite_check["contradictions"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn resolve_supersede_history_and_usage_age_tracking() {
    let judge = Arc::new(ScriptedJudge::new(|_, _, _| MockReply::Noul(0.95)));
    let c = test_epistia(None, Some(judge)).await;

    // 1. Seed initial decision + conflicting edge
    let first = call_tool(
        &c,
        "epistia_remember",
        json!({
            "source_uri": "mcp://adr/001",
            "source_text": "Embedder runs on Mac Mini (.29).",
            "nodes": [
                {"kind": "entity", "label": "Embedder", "body": "qwen3-embedding:4b"},
                {"kind": "entity", "label": "MacMini", "body": "192.0.2.29 16GB"},
                {"kind": "entity", "label": "LlamaBox", "body": "192.0.2.38 llama.cpp host"}
            ],
            "edges": [
                {"src": "Embedder", "rel_label": "runs_on", "rel_body": "hosted on .29", "dst": "MacMini"}
            ],
            "verify": true
        }),
    )
    .await
    .unwrap();
    let old_edge_id = first["edge_ids"][0].as_str().unwrap().to_string();

    // 2. Supersede inline: move Embedder from MacMini to LlamaBox
    let sup = call_tool(
        &c,
        "epistia_resolve",
        json!({
            "action": "supersede",
            "old_edge_id": old_edge_id,
            "replacement": {
                "src": "Embedder",
                "rel_label": "runs_on",
                "rel_body": "hosted on .38 llama.cpp",
                "dst": "LlamaBox"
            },
            "reason": "Freed 3GB RAM on 16GB Mac Mini for Kev"
        }),
    )
    .await
    .unwrap();
    assert_eq!(sup["old_status"], "superseded");
    assert_eq!(sup["new_status"], "confirmed");
    let new_edge_id = sup["new_edge_id"].as_str().unwrap().to_string();

    // 3. Default recall excludes superseded edge, records usage + age on nodes and active edge
    let active = call_tool(
        &c,
        "epistia_recall",
        json!({ "query": "Embedder", "mode": "text", "hops": 1 }),
    )
    .await
    .unwrap();
    let active_edges = active["context_edges"].as_array().unwrap();
    assert_eq!(active_edges.len(), 1);
    assert_eq!(active_edges[0]["id"], new_edge_id);
    assert!(active_edges[0]["usage"]["use_count"].as_i64().unwrap() >= 1);
    assert!(active_edges[0]["age_days"].as_f64().is_some());
    assert!(active["hits"][0]["usage"]["use_count"].as_i64().unwrap() >= 1);
    assert!(active["hits"][0]["age_days"].as_f64().is_some());

    // 4. Recall with include_superseded=true surfaces full history
    let with_hist = call_tool(
        &c,
        "epistia_recall",
        json!({ "query": "Embedder", "mode": "text", "hops": 1, "include_superseded": true }),
    )
    .await
    .unwrap();
    assert_eq!(with_hist["context_edges"].as_array().unwrap().len(), 2);

    // 5. Explain uncertainty on the superseded edge explains WHEN/WHY/BY WHOM it was replaced
    let exp = call_tool(
        &c,
        "epistia_explain_uncertainty",
        json!({ "edge_id": old_edge_id }),
    )
    .await
    .unwrap();
    let reasons = exp["uncertainty_reasons"].as_array().unwrap();
    assert!(
        reasons.iter().any(|r| r.as_str().unwrap().contains("superseded") && r.as_str().unwrap().contains("Freed 3GB")),
        "expected superseded motivation in {reasons:?}"
    );
}

#[tokio::test]
async fn workspace_multi_db_switching_creation_and_path_guard() {
    let tmp = std::env::temp_dir().join(format!("epistia-mcp-ws-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&tmp).unwrap();
    // Write a minimal default.yaml sidecar to verify automatic inheritance on create=true
    std::fs::write(tmp.join("default.yaml"), "store:\n  namespace: proj\n").unwrap();

    let alpha_path = tmp.join("alpha.db");
    let alpha = Epistia::builder().sqlite(&alpha_path).namespace("alpha-ns").build().await.unwrap();
    let state = McpState::with_registry(
        Some(tmp.clone()),
        std::collections::HashMap::new(),
        "alpha".into(),
        alpha_path.clone(),
        alpha,
    );

    // Remember a node in alpha
    call_tool(
        &state,
        "epistia_remember",
        json!({
            "nodes": [{"kind": "entity", "label": "AlphaNode", "body": "Only in alpha"}]
        }),
    )
    .await
    .unwrap();

    // Path traversal must be rejected
    let bad = call_tool(
        &state,
        "epistia_workspace",
        json!({ "action": "switch", "db": "../escape", "create": true }),
    )
    .await;
    assert!(bad.is_err(), "path traversal db name must fail");

    // Switching to non-existent db without create=true must fail
    let missing = call_tool(
        &state,
        "epistia_workspace",
        json!({ "action": "switch", "db": "beta" }),
    )
    .await;
    assert!(missing.is_err());

    // Create & switch to `beta` -> inherits default.yaml sidecar!
    let sw = call_tool(
        &state,
        "epistia_workspace",
        json!({ "action": "switch", "db": "beta", "create": true }),
    )
    .await
    .unwrap();
    assert_eq!(sw["active_db"], "beta");
    assert_eq!(sw["created"], true);
    assert_eq!(sw["sidecar_copied"], true);
    assert_eq!(sw["active_namespace"], "proj");
    assert!(tmp.join("beta.db.yaml").exists());

    // AlphaNode must NOT exist in beta
    let rec_beta = call_tool(
        &state,
        "epistia_recall",
        json!({ "query": "AlphaNode", "mode": "text" }),
    )
    .await
    .unwrap();
    assert_eq!(rec_beta["hits"].as_array().unwrap().len(), 0);

    // Switch back to alpha -> auto-selects alpha-ns and sees AlphaNode again
    let back = call_tool(
        &state,
        "epistia_workspace",
        json!({ "action": "switch", "db": "alpha" }),
    )
    .await
    .unwrap();
    assert_eq!(back["active_db"], "alpha");
    assert_eq!(back["active_namespace"], "alpha-ns");
    let rec_alpha = call_tool(
        &state,
        "epistia_recall",
        json!({ "query": "AlphaNode", "mode": "text" }),
    )
    .await
    .unwrap();
    assert_eq!(rec_alpha["hits"].as_array().unwrap().len(), 1);

    // Switch namespace inside alpha
    let sw_ns = call_tool(
        &state,
        "epistia_workspace",
        json!({ "action": "switch", "namespace": "other-ns" }),
    )
    .await
    .unwrap();
    assert_eq!(sw_ns["active_namespace"], "other-ns");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn open_view_starts_reports_and_stops_embedded_viewer() {
    let state = test_epistia(None, None).await;

    // Open viewer on an auto-selected free localhost port
    let opened = call_tool(
        &state,
        "epistia_open_view",
        json!({ "action": "open" }),
    )
    .await
    .unwrap();
    assert_eq!(opened["running"], true);
    let url = opened["url"].as_str().unwrap();
    assert!(url.starts_with("http://127.0.0.1:"), "unexpected url: {url}");
    assert!(url.contains("?ns=test-mem"));

    // Calling open again on the same db reuses the running server without restart
    let again = call_tool(
        &state,
        "epistia_open_view",
        json!({ "action": "open" }),
    )
    .await
    .unwrap();
    assert_eq!(again["restarted"], false);
    assert_eq!(again["port"], opened["port"]);

    // Status reflects running server
    let st = call_tool(&state, "epistia_open_view", json!({ "action": "status" }))
        .await
        .unwrap();
    assert_eq!(st["running"], true);

    // Stop shuts it down cleanly
    let stopped = call_tool(&state, "epistia_open_view", json!({ "action": "stop" }))
        .await
        .unwrap();
    assert_eq!(stopped["running"], false);
    assert_eq!(stopped["stopped"], true);
}

#[tokio::test]
async fn resolve_update_node_reembeds_and_records_provenance() {
    let embedder = Arc::new(CountingEmbedder::new(16));
    let state = test_epistia(Some(embedder.clone()), None).await;

    call_tool(
        &state,
        "epistia_remember",
        json!({
            "nodes": [
                { "kind": "entity", "label": "qwen3-embedding:4b", "body": "Hosted on Ollama at 192.0.2.29:11434." }
            ],
            "source_uri": "mcp://test/initial"
        }),
    )
    .await
    .unwrap();

    let upd = call_tool(
        &state,
        "epistia_resolve",
        json!({
            "action": "update_node",
            "node_label": "qwen3-embedding:4b",
            "body": "1024-dim MRL embedder hosted on LlamaBox at 192.0.2.38:8911/v1 (Q8_0, --pooling last).",
            "reason": "Migrated embedder off MacMini to LlamaBox",
            "source_uri": "mcp://test/migration"
        }),
    )
    .await
    .unwrap();

    assert_eq!(upd["action"], "update_node");
    assert_eq!(upd["reembedded"], true);
    assert!(upd["old_body"].as_str().unwrap().contains("192.0.2.29"));
    assert!(upd["body"].as_str().unwrap().contains("192.0.2.38:8911"));

    // Old stale text no longer matches FTS; new text matches hybrid + carries migration mention
    let old_hits = call_tool(&state, "epistia_recall", json!({ "query": "Ollama 192.0.2.29", "mode": "text" }))
        .await
        .unwrap();
    assert_eq!(old_hits["hits"].as_array().unwrap().len(), 0);

    let new_hits = call_tool(&state, "epistia_recall", json!({ "query": "LlamaBox 8911", "mode": "hybrid" }))
        .await
        .unwrap();
    let hits = new_hits["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 1);
    assert!(hits[0]["body"].as_str().unwrap().contains("192.0.2.38:8911"));
    let mentions = hits[0]["mentions"].as_array().unwrap();
    assert!(mentions.iter().any(|m| m["uri"] == "mcp://test/migration"));
}

#[tokio::test]
async fn remember_separates_relation_type_from_edge_note_and_avoids_body_collision() {
    let seen_prompts = Arc::new(Mutex::new(Vec::<String>::new()));
    let sp = seen_prompts.clone();
    let judge = Arc::new(ScriptedJudge::new(move |_qid, prompt, _opts| {
        sp.lock().unwrap().push(prompt.to_string());
        MockReply::Noul(0.92)
    }));
    let state = test_epistia(None, Some(judge)).await;

    // Case 1: Two edges share generic (rel_label, rel_body) with distinct edge-specific `note`s -> 1 relation node
    let rem = call_tool(
        &state,
        "epistia_remember",
        json!({
            "nodes": [
                { "kind": "entity", "label": "Kev", "body": "System One judge." },
                { "kind": "entity", "label": "Docling", "body": "Document parser." },
                { "kind": "entity", "label": "MacMini", "body": "16 GB host at 192.0.2.29." }
            ],
            "edges": [
                {
                    "src": "Kev",
                    "rel_label": "hosted_on",
                    "rel_body": "Service or model runs on host",
                    "note": "Runs via Ollama on :11434 solo with 48 KiB state cap",
                    "dst": "MacMini"
                },
                {
                    "src": "Docling",
                    "rel_label": "hosted_on",
                    "rel_body": "Service or model runs on host",
                    "note": "Document processing service sharing 16 GB host",
                    "dst": "MacMini"
                },
                // Case 2: Same rel_label with DIFFERENT rel_body (legacy habit) -> must NOT overwrite each other
                {
                    "src": "Kev",
                    "rel_label": "uses_rule",
                    "rel_body": "Kev enforces D35 atomic positive claims",
                    "dst": "MacMini"
                },
                {
                    "src": "Docling",
                    "rel_label": "uses_rule",
                    "rel_body": "Docling converts PDFs to markdown",
                    "dst": "MacMini"
                }
            ],
            "verify": true
        }),
    )
    .await
    .unwrap();
    assert_eq!(rem["edges_proposed"], 4);
    assert!(rem["telemetry"]["duration_ms"].is_u64());
    assert_eq!(rem["telemetry"]["edges_verified"], 4);

    // Verify only 1 `hosted_on` relation node exists, while 2 distinct `uses_rule` relation nodes exist
    let c = state.active_epistia().await;
    let rels = c.store().relation_nodes("test-mem").await.unwrap();
    let hosted_count = rels.iter().filter(|r| r.label == "hosted_on").count();
    assert_eq!(hosted_count, 1, "shared generic (rel_label, rel_body) should reuse one relation node");

    let uses_rule_count = rels.iter().filter(|r| r.label == "uses_rule").count();
    assert_eq!(uses_rule_count, 2, "distinct rel_body values must not silently collide");

    // Verify epistia_recall exposes each edge's own `note` cleanly
    let rec = call_tool(
        &state,
        "epistia_recall",
        json!({ "query": "MacMini", "mode": "text", "hops": 1 }),
    )
    .await
    .unwrap();
    let edges = rec["context_edges"].as_array().unwrap();
    let kev_hosted = edges
        .iter()
        .find(|e| e["src_label"] == "Kev" && e["relation"] == "hosted_on")
        .unwrap();
    let doc_hosted = edges
        .iter()
        .find(|e| e["src_label"] == "Docling" && e["relation"] == "hosted_on")
        .unwrap();
    assert_eq!(kev_hosted["rel_body"], "Service or model runs on host");
    assert_eq!(doc_hosted["rel_body"], "Service or model runs on host");
    assert!(kev_hosted["note"].as_str().unwrap().contains("48 KiB"));
    assert!(doc_hosted["note"].as_str().unwrap().contains("Document processing"));

    // Verify P1 entailment actually saw each edge's specific `note`
    let prompts = seen_prompts.lock().unwrap();
    assert!(prompts.iter().any(|p| p.contains("48 KiB")));
    assert!(prompts.iter().any(|p| p.contains("Document processing")));
}

#[tokio::test]
async fn judge_tools_report_timing_and_state_byte_telemetry() {
    let judge = Arc::new(ScriptedJudge::new(|_qid, _prompt, opts| match opts {
        Some(o) => {
            let mut v = Vec::new();
            for (i, id) in o.iter().enumerate() {
                v.push((id.clone(), if i == 0 { 0.88 } else { 0.04 }));
            }
            MockReply::Choice(v)
        }
        None => MockReply::Noul(0.91),
    }));
    let state = test_epistia(None, Some(judge)).await;

    call_tool(
        &state,
        "epistia_remember",
        json!({
            "nodes": [
                { "kind": "entity", "label": "Mimir", "body": "PostgreSQL database server at 192.0.2.55." }
            ]
        }),
    )
    .await
    .unwrap();

    let claim = call_tool(
        &state,
        "epistia_check_claim",
        json!({ "claim": "Mimir hosts PostgreSQL" }),
    )
    .await
    .unwrap();
    assert_eq!(claim["telemetry"]["judge_calls"], 1);
    assert!(claim["telemetry"]["state_bytes"].as_u64().unwrap() > 0);
    assert!(claim["telemetry"]["request_bytes"].as_u64().unwrap() > 0);
    assert_eq!(claim["telemetry"]["input_tokens"], 100);
    assert_eq!(claim["telemetry"]["retried"], false);

    let reason = call_tool(
        &state,
        "epistia_reason",
        json!({ "query": "Which server hosts PostgreSQL?" }),
    )
    .await
    .unwrap();
    assert_eq!(reason["telemetry"]["judge_calls"], 1);
    assert!(reason["telemetry"]["state_bytes"].as_u64().unwrap() > 0);
    assert_eq!(reason["telemetry"]["input_tokens"], 100);
    assert_eq!(reason["telemetry"]["calls"].as_array().unwrap().len(), 1);

    let did = reason["decision_id"].as_str().unwrap();
    let explained = call_tool(
        &state,
        "epistia_explain_uncertainty",
        json!({ "decision_id": did }),
    )
    .await
    .unwrap();
    assert!(explained["decision"]["request_bytes"].as_u64().unwrap() > 0);
    assert!(explained["decision"]["state_bytes"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn epistia_ask_executes_direct_plans_with_zero_router_llm() {
    let judge = Arc::new(ScriptedJudge::new(|_qid, _prompt, _| MockReply::Noul(0.03)));
    let state = test_epistia(None, Some(judge)).await;

    call_tool(
        &state,
        "epistia_remember",
        json!({
            "nodes": [
                { "kind": "entity", "label": "MacMini", "body": "16 GB host at 192.0.2.29." },
                { "kind": "entity", "label": "Docling", "body": "Document parser." },
                { "kind": "entity", "label": "Kev", "body": "System One judge." }
            ],
            "edges": [
                { "src": "Docling", "rel_label": "hosted_on", "rel_body": "Service runs on host", "dst": "MacMini" },
                { "src": "Kev", "rel_label": "hosted_on", "rel_body": "Service runs on host", "dst": "MacMini" }
            ]
        }),
    )
    .await
    .unwrap();

    // Confirm both edges so symbolic check sees confirmed edges
    let c = state.active_epistia().await;
    for e in c.store().proposed_edges(c.namespace()).await.unwrap() {
        c.review_edge(&e.id, epistia::EdgeStatus::Confirmed, None).await.unwrap();
    }

    // 1. Symbolic uniqueness check via epistia_ask direct plan (0 LLM, 0 Kev)
    let sym = call_tool(
        &state,
        "epistia_ask",
        json!({
            "plan": {
                "kind": "symbolic_check",
                "check": {
                    "op": "shared_targets",
                    "rel_label": "hosted_on",
                    "expect_unique": true
                }
            }
        }),
    )
    .await
    .unwrap();
    assert_eq!(sym["status"], "counterexample_found");
    assert_eq!(sym["counterexamples"][0]["target_label"], "MacMini");
    assert_eq!(sym["telemetry"]["judge_calls"], 0);

    // 2. Negated claim via epistia_ask direct plan -> honest open_world_unproven
    let neg = call_tool(
        &state,
        "epistia_ask",
        json!({
            "plan": {
                "kind": "negated_claim",
                "positive_claim": "MacMini runs Redis"
            }
        }),
    )
    .await
    .unwrap();
    assert_eq!(neg["status"], "open_world_unproven");
}

#[tokio::test]
async fn epistia_recall_ppr_mode_surfaces_multihop_bridging_entity() {
    let state = test_epistia(None, None).await;

    // Build HippoRAG-style bridging graph:
    // Stanford <--[professor_at]-- Thomas Sudhof --[researches]--> Alzheimer's
    // Stanford <--[professor_at]-- Distractor Prof --[researches]--> Quantum Optics
    call_tool(
        &state,
        "epistia_remember",
        json!({
            "nodes": [
                { "kind": "entity", "label": "Stanford", "body": "Research university in California." },
                { "kind": "entity", "label": "Alzheimer's", "body": "Neurodegenerative disorder." },
                { "kind": "entity", "label": "Thomas Sudhof", "body": "Nobel laureate neuroscientist." },
                { "kind": "entity", "label": "Distractor Prof", "body": "Physics faculty member." },
                { "kind": "concept", "label": "Quantum Optics", "body": "Light-matter physics subfield." }
            ],
            "edges": [
                { "src": "Thomas Sudhof", "rel_label": "professor_at", "dst": "Stanford" },
                { "src": "Thomas Sudhof", "rel_label": "researches", "dst": "Alzheimer's" },
                { "src": "Distractor Prof", "rel_label": "professor_at", "dst": "Stanford" },
                { "src": "Distractor Prof", "rel_label": "researches", "dst": "Quantum Optics" }
            ]
        }),
    )
    .await
    .unwrap();

    // Confirm all edges
    let c = state.active_epistia().await;
    for e in c.store().proposed_edges(c.namespace()).await.unwrap() {
        c.review_edge(&e.id, epistia::EdgeStatus::Confirmed, None).await.unwrap();
    }

    // Notice "Thomas Sudhof" does NOT appear in the query text — only Stanford and Alzheimer's do!
    let res = call_tool(
        &state,
        "epistia_recall",
        json!({
            "query": "Stanford Alzheimer's",
            "mode": "ppr",
            "limit": 5,
            "hops": 1
        }),
    )
    .await
    .unwrap();

    assert_eq!(res["mode"], "ppr");
    let hits = res["hits"].as_array().unwrap();
    let sudhof_idx = hits
        .iter()
        .position(|h| h["label"] == "Thomas Sudhof")
        .expect("Thomas Sudhof must be surfaced by PPR");
    let distractor_idx = hits
        .iter()
        .position(|h| h["label"] == "Distractor Prof")
        .unwrap_or(usize::MAX);
    assert!(
        sudhof_idx < distractor_idx,
        "bridging entity Thomas Sudhof must outrank Distractor Prof: {hits:#?}"
    );
    assert_eq!(hits[sudhof_idx]["is_seed"], false);
    assert!(hits[sudhof_idx]["ppr_score"].as_f64().unwrap() > 0.0);
}

#[tokio::test]
async fn epistia_ask_list_matching_returns_multiple_matches_via_mcp() {
    let judge = Arc::new(ScriptedJudge::new(|_qid, prompt, _| {
        if prompt.contains("Docling") || prompt.contains("Kev") {
            MockReply::Noul(0.95)
        } else {
            MockReply::Noul(0.05)
        }
    }));
    let state = test_epistia(None, Some(judge)).await;

    call_tool(
        &state,
        "epistia_remember",
        json!({
            "nodes": [
                { "kind": "topic", "label": "MacMini", "body": "16 GB host at 192.0.2.29." },
                { "kind": "topic", "label": "Docling", "body": "Document parser." },
                { "kind": "topic", "label": "Kev", "body": "System One judge." },
                { "kind": "topic", "label": "Redis", "body": "Unrelated cache." }
            ],
            "edges": [
                { "src": "Docling", "rel_label": "hosted_on", "dst": "MacMini" },
                { "src": "Kev", "rel_label": "hosted_on", "dst": "MacMini" }
            ]
        }),
    )
    .await
    .unwrap();

    let c = state.active_epistia().await;
    for e in c.store().proposed_edges(c.namespace()).await.unwrap() {
        c.review_edge(&e.id, epistia::EdgeStatus::Confirmed, None).await.unwrap();
    }

    let res = call_tool(
        &state,
        "epistia_ask",
        json!({
            "plan": {
                "kind": "list_matching",
                "search_query": "MacMini",
                "predicate_template": "{subject} is hosted on MacMini",
                "node_kind": "topic",
                "max_hops": 2
            }
        }),
    )
    .await
    .unwrap();

    assert_eq!(res["status"], "confident");
    let labels: Vec<&str> = res["data"]["matches"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["label"].as_str())
        .collect();
    assert!(labels.contains(&"Docling"), "expected Docling in {labels:?}");
    assert!(labels.contains(&"Kev"), "expected Kev in {labels:?}");
    assert!(!labels.contains(&"MacMini"), "anchor object MacMini must not appear as match");
}

#[tokio::test]
async fn bitemporal_remember_supersede_and_as_of_recall_via_mcp() {
    let c = Epistia::builder().sqlite(":memory:").namespace("homelab").build().await.unwrap();
    let state = McpState::from_epistia("homelab", None, c);

    // 1. Store initial edge valid from 2024-01-01 + a future edge valid from 2030-01-01
    let rem = call_tool(
        &state,
        "epistia_remember",
        json!({
            "nodes": [
                { "kind": "topic", "label": "PostgreSQL", "body": "Relational database" },
                { "kind": "topic", "label": "OldBox", "body": "Old server" },
                { "kind": "topic", "label": "Mimir", "body": "Current server" },
                { "kind": "topic", "label": "FutureCluster", "body": "Planned 2030 cluster" }
            ],
            "edges": [
                { "src": "PostgreSQL", "rel_label": "runs_on", "dst": "OldBox", "valid_from": "2024-01-01" },
                { "src": "PostgreSQL", "rel_label": "runs_on", "dst": "FutureCluster", "valid_from": "2030-01-01" }
            ]
        }),
    )
    .await
    .unwrap();
    let e_old_id = rem["edge_ids"][0].as_str().unwrap().to_string();
    let e_fut_id = rem["edge_ids"][1].as_str().unwrap().to_string();

    // Confirm both initial edges
    call_tool(&state, "epistia_resolve", json!({ "action": "confirm_edge", "edge_id": e_old_id })).await.unwrap();
    call_tool(&state, "epistia_resolve", json!({ "action": "confirm_edge", "edge_id": e_fut_id })).await.unwrap();

    // 2. Supersede OldBox with Mimir starting 2025-06-01 -> auto-closes OldBox.valid_until!
    call_tool(
        &state,
        "epistia_resolve",
        json!({
            "action": "supersede",
            "old_edge_id": e_old_id,
            "replacement": {
                "src": "PostgreSQL",
                "rel_label": "runs_on",
                "dst": "Mimir",
                "valid_from": "2025-06-01"
            },
            "reason": "Migrated PostgreSQL to Mimir"
        }),
    )
    .await
    .unwrap();

    // 3. Default recall ("now"): sees ONLY Mimir (neither retired OldBox nor future 2030 cluster)
    let rec_now = call_tool(
        &state,
        "epistia_recall",
        json!({ "query": "PostgreSQL", "mode": "text", "hops": 1 }),
    )
    .await
    .unwrap();
    let now_dsts: Vec<&str> = rec_now["context_edges"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| e["dst_label"].as_str())
        .collect();
    assert_eq!(now_dsts, vec!["Mimir"]);

    // 4. Time-travel recall `as_of: "2025-03-01"`: sees ONLY OldBox (with valid_until stamped)!
    let rec_past = call_tool(
        &state,
        "epistia_recall",
        json!({ "query": "PostgreSQL", "mode": "text", "hops": 1, "as_of": "2025-03-01" }),
    )
    .await
    .unwrap();
    let past_edges = rec_past["context_edges"].as_array().unwrap();
    assert_eq!(past_edges.len(), 1);
    assert_eq!(past_edges[0]["dst_label"], "OldBox");
    assert_eq!(past_edges[0]["valid_until"], "2025-06-01T00:00:00.000Z");

    // 5. Full timeline (`include_superseded: true`): sees all 3 edges (OldBox, Mimir, FutureCluster)!
    let rec_all = call_tool(
        &state,
        "epistia_recall",
        json!({ "query": "PostgreSQL", "mode": "text", "hops": 1, "include_superseded": true }),
    )
    .await
    .unwrap();
    assert_eq!(rec_all["context_edges"].as_array().unwrap().len(), 3);
}

#[tokio::test]
async fn remember_and_resolve_update_node_props_roundtrip() {
    let state = test_epistia(None, None).await;

    let rem = call_tool(
        &state,
        "epistia_remember",
        json!({
            "nodes": [{
                "kind": "domain_concept",
                "label": "Heffingsgrondslag",
                "body": "De maatstaf waarover de belasting wordt berekend.",
                "props": {
                    "review_status": "proposed",
                    "archived": false,
                    "hidden_prop_token": "not_in_fts_42"
                }
            }]
        }),
    )
    .await
    .unwrap();
    let nid = rem["nodes"][0]["id"].as_str().unwrap().to_string();

    // Recall finds by body and includes structured `props`
    let rec = call_tool(
        &state,
        "epistia_recall",
        json!({ "query": "Heffingsgrondslag", "mode": "text", "hops": 0 }),
    )
    .await
    .unwrap();
    assert_eq!(rec["hits"][0]["props"]["review_status"], "proposed");
    assert_eq!(rec["hits"][0]["props"]["archived"], false);

    // Props stay strictly outside FTS5
    let no_hit = call_tool(
        &state,
        "epistia_recall",
        json!({ "query": "not_in_fts_42", "mode": "text", "hops": 0 }),
    )
    .await
    .unwrap();
    assert_eq!(no_hit["hits"].as_array().unwrap().len(), 0);

    // Merge-patch via epistia_resolve(action=update_node, merge_props=...) without re-embedding
    let upd = call_tool(
        &state,
        "epistia_resolve",
        json!({
            "action": "update_node",
            "node_id": nid,
            "merge_props": {
                "review_status": "confirmed",
                "reviewed_by": "alice",
                "hidden_prop_token": null
            }
        }),
    )
    .await
    .unwrap();
    assert_eq!(upd["reembedded"], false);
    assert_eq!(
        upd["props"],
        json!({
            "review_status": "confirmed",
            "reviewed_by": "alice",
            "archived": false
        })
    );
}

#[tokio::test]
async fn mcp_resources_enriched_instructions_and_build_summaries_end_to_end() {
    let state = test_epistia(None, None).await;

    // 1. initialize advertises resources capability & rich self-documenting instructions
    let init = handle_request(
        &state,
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}),
    )
    .await
    .unwrap();
    assert!(init["result"]["capabilities"]["resources"].is_object());
    let instr = init["result"]["instructions"].as_str().unwrap();
    assert!(instr.contains("epistia_ask"));
    assert!(instr.contains("global_summary"));
    assert!(instr.contains("build_summaries"));
    assert!(instr.contains("epistia://guide/ask-plans"));

    // 2. resources/list exposes all 4 guides + live workspace status
    let list = handle_request(
        &state,
        json!({"jsonrpc":"2.0","id":2,"method":"resources/list","params":{}}),
    )
    .await
    .unwrap();
    let uris: Vec<&str> = list["result"]["resources"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|r| r["uri"].as_str())
        .collect();
    assert_eq!(
        uris,
        vec![
            "epistia://guide",
            "epistia://guide/ask-plans",
            "epistia://guide/communities",
            "epistia://guide/memory-workflow",
            "epistia://workspace/current",
        ]
    );

    // 3. Static guides return clean Markdown content
    for uri in [
        "epistia://guide",
        "epistia://guide/ask-plans",
        "epistia://guide/communities",
        "epistia://guide/memory-workflow",
    ] {
        let r = handle_request(
            &state,
            json!({"jsonrpc":"2.0","id":3,"method":"resources/read","params":{"uri": uri}}),
        )
        .await
        .unwrap();
        let text = r["result"]["contents"][0]["text"].as_str().unwrap();
        assert!(text.len() > 200, "guide {uri} should contain rich documentation");
    }

    // 4. Unknown resource returns JSON-RPC error -32002
    let bad = handle_request(
        &state,
        json!({"jsonrpc":"2.0","id":4,"method":"resources/read","params":{"uri":"epistia://nope"}}),
    )
    .await
    .unwrap();
    assert_eq!(bad["error"]["code"], -32002);

    // 5. Live epistia://workspace/current initially reports summaries_layer_ready = false
    let ws1 = handle_request(
        &state,
        json!({"jsonrpc":"2.0","id":5,"method":"resources/read","params":{"uri":"epistia://workspace/current"}}),
    )
    .await
    .unwrap();
    let ws1_json: Value =
        serde_json::from_str(ws1["result"]["contents"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(ws1_json["summaries_layer_ready"], false);

    // 6. Seed a small connected 4-node cluster and build extractive summaries directly via MCP!
    let c = state.active_epistia().await;
    let n1 = c.add_node(epistia::Node::new("topic", "Epistia", "Knowledge graph")).await.unwrap();
    let n2 = c.add_node(epistia::Node::new("topic", "Kev", "Decision judge")).await.unwrap();
    let n3 = c.add_node(epistia::Node::new("topic", "SQLite", "Embedded store")).await.unwrap();
    let n4 = c.add_node(epistia::Node::new("topic", "Louvain", "Community detection")).await.unwrap();
    let rel = c.relation("uses", "Uses component").await.unwrap();
    for (a, b) in [(&n1, &n2), (&n1, &n3), (&n1, &n4), (&n2, &n3), (&n4, &n3)] {
        c.add_edge(epistia::Edge {
            status: epistia::EdgeStatus::Confirmed,
            ..epistia::Edge::proposed(a, &rel, b)
        })
        .await
        .unwrap();
    }

    let built = call_tool(
        &state,
        "epistia_layers",
        json!({
            "action": "build_summaries",
            "use_llm": false,
            "verify_faithfulness": false
        }),
    )
    .await
    .unwrap();
    assert!(built["summaries_created"].as_u64().unwrap() >= 1);

    // 7. Live epistia://workspace/current now reports summaries_layer_ready = true!
    let ws2 = handle_request(
        &state,
        json!({"jsonrpc":"2.0","id":6,"method":"resources/read","params":{"uri":"epistia://workspace/current"}}),
    )
    .await
    .unwrap();
    let ws2_json: Value =
        serde_json::from_str(ws2["result"]["contents"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(ws2_json["summaries_layer_ready"], true);
    assert!(ws2_json["summaries_node_count"].as_u64().unwrap() >= 1);
}

#[tokio::test]
async fn remember_corroboration_same_src_rel_conflict_and_mode_validation() {
    let judge = Arc::new(ScriptedJudge::new(|_, _, _| MockReply::Noul(0.95)));
    let state = test_epistia(None, Some(judge)).await;

    // Passing BOTH `text` and `nodes` is rejected clearly
    let err = call_tool(
        &state,
        "epistia_remember",
        json!({
            "text": "Kev runs on MacMini",
            "nodes": [{"kind": "topic", "label": "Kev", "body": "Judge"}]
        }),
    )
    .await;
    assert!(err.is_err());

    // 1. Store & confirm Kev --[runs_on]--> MacMini
    let r1 = call_tool(
        &state,
        "epistia_remember",
        json!({
            "source_uri": "mcp://session/1",
            "source_text": "Kev runs on MacMini.",
            "nodes": [
                {"kind": "topic", "label": "Kev", "body": "Decision judge"},
                {"kind": "topic", "label": "MacMini", "body": "Server .29"}
            ],
            "edges": [
                {"src": "Kev", "rel_label": "runs_on", "rel_body": "hosted on", "dst": "MacMini"}
            ],
            "verify": true
        }),
    )
    .await
    .unwrap();
    let old_eid = r1["edge_ids"][0].as_str().unwrap().to_string();

    // 2. Second source corroborating same fact -> corroborates instead of duplicating!
    let r2 = call_tool(
        &state,
        "epistia_remember",
        json!({
            "source_uri": "mcp://session/2",
            "source_text": "Confirmed: Kev runs on MacMini.",
            "nodes": [],
            "edges": [
                {"src": "Kev", "rel_label": "runs_on", "rel_body": "hosted on", "dst": "MacMini"}
            ]
        }),
    )
    .await
    .unwrap();
    assert_eq!(r2["edges_proposed"], 0);
    assert_eq!(r2["edges_corroborated"], 1);
    assert_eq!(r2["corroborated_edge_ids"][0], old_eid);

    // 3. Move Kev to LlamaBox -> same_src_rel P4 conflict detected honestly!
    let r3 = call_tool(
        &state,
        "epistia_remember",
        json!({
            "source_uri": "mcp://session/3",
            "source_text": "Kev now runs on LlamaBox.",
            "nodes": [
                {"kind": "topic", "label": "LlamaBox", "body": "GPU box .38"}
            ],
            "edges": [
                {"src": "Kev", "rel_label": "runs_on", "rel_body": "hosted on", "dst": "LlamaBox"}
            ],
            "verify": true
        }),
    )
    .await
    .unwrap();
    let conflicts = r3["contradictions"].as_array().unwrap();
    assert_eq!(conflicts.len(), 1);
    assert_eq!(conflicts[0]["scope"], "same_src_rel");
    assert_eq!(conflicts[0]["existing_edge_id"], old_eid);
}

#[tokio::test]
async fn mcp_query_nodes_clear_props_prompts_list_and_auto_llm_summaries() {
    let state = test_epistia(None, None).await;

    // 1. prompts/list succeeds cleanly with empty list
    let prompts = handle_request(
        &state,
        json!({"jsonrpc": "2.0", "id": 99, "method": "prompts/list"}),
    )
    .await
    .unwrap();
    let pnames: Vec<&str> = prompts["result"]["prompts"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|p| p["name"].as_str())
        .collect();
    assert_eq!(
        pnames,
        vec!["briefing", "record_adr", "preflight_refactor", "session_handoff"]
    );

    // 2. Seed structured nodes (including hyphenated prop key and boolean flag)
    let rem = call_tool(
        &state,
        "epistia_remember",
        json!({
            "source_uri": "mcp://docs/laws",
            "nodes": [
                {
                    "kind": "article",
                    "label": "Art 99",
                    "body": "Document clause 99.",
                    "props": { "doc-id": "DOC-0099", "archived": false, "rank": 10 }
                },
                {
                    "kind": "article",
                    "label": "Art 100",
                    "body": "Document clause 100.",
                    "props": { "doc-id": "DOC-0100", "archived": true, "rank": 5 }
                }
            ],
            "edges": []
        }),
    )
    .await
    .unwrap();
    let art99_id = rem["nodes"][0]["id"].as_str().unwrap().to_string();

    // 3. Query via epistia_ask symbolic_check query_nodes (0 LLM, 0 judge calls)
    let asked = call_tool(
        &state,
        "epistia_ask",
        json!({
            "plan": {
                "kind": "symbolic_check",
                "check": {
                    "op": "query_nodes",
                    "kinds": ["article"],
                    "props": [
                        { "path": "doc-id", "op": "eq", "value": "DOC-0099" },
                        { "path": "archived", "op": "missing_or_eq", "value": false }
                    ],
                    "order_by": "prop_desc:rank"
                }
            }
        }),
    )
    .await
    .unwrap();
    assert_eq!(asked["status"], "confident");
    assert_eq!(asked["data"]["total_matching"], 1);
    assert_eq!(asked["data"]["nodes"][0]["id"], art99_id);
    assert_eq!(asked["data"]["nodes"][0]["props"]["doc-id"], "DOC-0099");

    // 4. clear_props resets node.props to null with 0 embedder calls
    let cleared = call_tool(
        &state,
        "epistia_resolve",
        json!({
            "action": "update_node",
            "node_id": art99_id,
            "clear_props": true
        }),
    )
    .await
    .unwrap();
    assert_eq!(cleared["reembedded"], false);
    assert!(cleared["props"].is_null());

    // 5. build_summaries omitting `use_llm` auto-detects unconfigured LLM and uses fast extractive fallback
    let c = state.active_epistia().await;
    let n1 = c.add_node(epistia::Node::new("topic", "Epistia", "Knowledge graph")).await.unwrap();
    let n2 = c.add_node(epistia::Node::new("topic", "Kev", "Judge")).await.unwrap();
    let n3 = c.add_node(epistia::Node::new("topic", "SQLite", "Store")).await.unwrap();
    let rel = c.relation("uses", "Uses").await.unwrap();
    for (a, b) in [(&n1, &n2), (&n2, &n3), (&n1, &n3)] {
        c.add_edge(epistia::Edge {
            status: epistia::EdgeStatus::Confirmed,
            ..epistia::Edge::proposed(a, &rel, b)
        })
        .await
        .unwrap();
    }
    let sum_rep = call_tool(
        &state,
        "epistia_layers",
        json!({
            "action": "build_summaries",
            "verify_faithfulness": false
        }),
    )
    .await
    .unwrap();
    assert!(sum_rep["summaries_created"].as_u64().unwrap() >= 1);

    // 6. epistia_resolve(alias_node & update_edge) records undoable audit events for epistia_state(undo/redo)
    let dup = c
        .add_node(epistia::Node::new("topic", "SQLite 3", "Local SQLite store"))
        .await
        .unwrap();
    let e_test = c
        .add_edge(epistia::Edge {
            status: epistia::EdgeStatus::Confirmed,
            ..epistia::Edge::proposed(&n1, &rel, &dup)
        })
        .await
        .unwrap();
    call_tool(
        &state,
        "epistia_resolve",
        json!({
            "action": "update_edge",
            "edge_id": e_test,
            "props": { "scope": "local" }
        }),
    )
    .await
    .unwrap();
    call_tool(
        &state,
        "epistia_resolve",
        json!({
            "action": "alias_node",
            "alias_id": dup,
            "canonical_id": n3,
            "reason": "Same datastore"
        }),
    )
    .await
    .unwrap();
    assert_eq!(c.list_node_aliases(None).await.unwrap().len(), 1);

    // Undo alias_node via epistia_state
    call_tool(&state, "epistia_state", json!({ "action": "undo" }))
        .await
        .unwrap();
    assert!(c.list_node_aliases(None).await.unwrap().is_empty());

    // Undo update_edge via epistia_state
    call_tool(&state, "epistia_state", json!({ "action": "undo" }))
        .await
        .unwrap();
    assert!(
        c.store()
            .get_edge(c.namespace(), &e_test)
            .await
            .unwrap()
            .unwrap()
            .props
            .is_none()
    );
}
