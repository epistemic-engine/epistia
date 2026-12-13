//! Phase 4 offline tests: patterns P1–P5, pruning with pruned[], provenance,
//! D35 guard, D39-consistent status policy — against a scripted mock judge.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use epistia::judge::{budget, state_sha256, Answer, AnswerValue, Gate, Judge, JudgeCaps, Judgement, QType, ReasonOpts, Usage};
use epistia::{Epistia, Edge, EdgeStatus, Error, Node, Questions, Result};
use serde_json::{json, Value};

#[derive(Clone)]
enum Script {
    Noul(f32),
    Choice(Vec<(String, f32)>),
    Score(f64, f32),
}

struct ScriptedJudge {
    caps: JudgeCaps,
    script: HashMap<String, Script>,
    calls: Arc<AtomicUsize>,
    states: Arc<std::sync::Mutex<Vec<Value>>>,
}

impl ScriptedJudge {
    fn new(calls: Arc<AtomicUsize>) -> Self {
        Self {
            caps: JudgeCaps {
                max_choice: 255, min_choice: 1, max_score: 255, min_score: 1,
                max_state_bytes: 128 * 1024, max_batch: 20, max_questions: 64,
            },
            script: HashMap::new(),
            calls,
            states: Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }
    fn small_state(mut self, bytes: usize) -> Self {
        self.caps.max_state_bytes = bytes;
        self
    }
}

#[async_trait]
impl Judge for ScriptedJudge {
    fn model(&self) -> &str {
        "scripted-judge"
    }
    async fn caps(&self) -> Result<JudgeCaps> {
        Ok(self.caps.clone())
    }
    async fn ask(&self, state: &Value, questions: &Questions, opts: &ReasonOpts) -> Result<Judgement> {
        budget::check(state, questions, &self.caps)?;
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.states.lock().unwrap().push(state.clone());
        let mut answers = BTreeMap::new();
        for (id, q) in questions.iter() {
            let script = self.script.get(id).cloned().unwrap_or(match q {
                epistia::judge::Question::Noul { .. } => Script::Noul(0.95),
                epistia::judge::Question::Choice { options, .. } => {
                    Script::Choice(options.iter().map(|(l, _)| (l.clone(), if l == "none" { 0.05 } else { 0.9 })).collect())
                }
                epistia::judge::Question::Score { .. } => Script::Score(3.0, 0.9),
            });
            let answer = match script {
                Script::Noul(p) => {
                    let value = p > 0.5;
                    let margin = (p - 0.5).abs();
                    Answer {
                        qtype: QType::Noul,
                        value: AnswerValue::Bool(value),
                        probability: if value { p } else { 1.0 - p },
                        margin,
                        gate: if margin >= opts.margin { Gate::Accepted } else { Gate::BelowMargin },
                        confidence: p.max(1.0 - p),
                        probabilities: BTreeMap::from([("true".into(), p), ("false".into(), 1.0 - p)]),
                        legend: None,
                    }
                }
                Script::Choice(probs) => {
                    let probs: BTreeMap<String, f32> = probs.into_iter().collect();
                    let winner = probs.iter().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0.clone();
                    let p1 = probs[&winner];
                    let p2 = probs.iter().filter(|(k, _)| **k != winner).map(|(_, v)| *v).fold(0.0, f32::max);
                    let margin = p1 - p2;
                    Answer {
                        qtype: QType::Choice,
                        value: AnswerValue::Choice(winner),
                        probability: p1,
                        margin,
                        gate: if margin >= opts.margin { Gate::Accepted } else { Gate::BelowMargin },
                        confidence: 0.9,
                        probabilities: probs,
                        legend: None,
                    }
                }
                Script::Score(mean, conf) => Answer {
                    qtype: QType::Score,
                    value: AnswerValue::Score(mean),
                    probability: conf,
                    margin: conf,
                    gate: if conf >= opts.margin { Gate::Accepted } else { Gate::BelowMargin },
                    confidence: conf,
                    probabilities: BTreeMap::from([("3".into(), conf)]),
                    legend: None,
                },
            };
            answers.insert(id.clone(), answer);
        }
        Ok(Judgement {
            model: self.model().to_string(),
            answers,
            usage: Usage { input_tokens: 100, output_tokens: 0 },
            state_sha256: state_sha256(state),
            raw_request: json!({"state": state, "questions": questions.to_json()}).to_string(),
            raw_response: "{\"answers\": \"scripted\"}".to_string(),
            decision_id: None,
            duration_ms: 0,
            retried: false,
        })
    }
}

async fn setup(judge: ScriptedJudge) -> Epistia {
    Epistia::builder().sqlite(":memory:").namespace("t").judge(judge).build().await.unwrap()
}

fn confirmed(src: &str, rel: &str, dst: &str) -> Edge {
    Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(src, rel, dst) }
}

#[tokio::test]
async fn p1_status_policy_per_edge() {
    // Use fixed node ids so edge ids can be scripted deterministically:
    // edges accept explicit ids too.
    let calls = Arc::new(AtomicUsize::new(0));
    let mut judge = ScriptedJudge::new(calls.clone());
    judge.script.insert("e-yes".into(), Script::Noul(0.95));
    judge.script.insert("e-no".into(), Script::Noul(0.02));
    judge.script.insert("e-mid".into(), Script::Noul(0.576));
    let c = setup(judge).await;
    let a = c.add_node(Node::new("entity", "A", "").id("a")).await.unwrap();
    let b = c.add_node(Node::new("entity", "B", "").id("b")).await.unwrap();
    let r = c.add_node(Node::new("relation", "runs on", "hosted on").id("r")).await.unwrap();
    c.add_edge(Edge { id: Some("e-yes".into()), ..Edge::proposed(&a, &r, &b) }).await.unwrap();
    c.add_edge(Edge { id: Some("e-no".into()), ..Edge::proposed(&a, &r, &b) }).await.unwrap();
    c.add_edge(Edge { id: Some("e-mid".into()), ..Edge::proposed(&a, &r, &b) }).await.unwrap();
    let results = c.entail_pending(ReasonOpts::default()).await.unwrap();
    let by_id: HashMap<_, _> = results.iter().map(|r| (r.edge_id.clone(), r)).collect();
    assert_eq!(by_id["e-yes"].status, EdgeStatus::Confirmed);
    assert_eq!(by_id["e-no"].status, EdgeStatus::Rejected);
    // D39: below margin stays proposed — flagged, caller decides
    assert_eq!(by_id["e-mid"].status, EdgeStatus::Tentative);
    assert_eq!(by_id["e-mid"].answer.gate, Gate::BelowMargin);
    // judge_p recorded for all
    let mid = c.store().get_edge(c.namespace(), "e-mid").await.unwrap().unwrap();
    assert!((mid.judge_p.unwrap() - 0.576).abs() < 1e-6);
    let st = c.store().namespace_stats(c.namespace()).await.unwrap();
    assert_eq!(st.decisions, 1); // one batched request, logged (D8)
}

#[tokio::test]
async fn p2_reason_fills_p_relevant_and_provenance() {
    let calls = Arc::new(AtomicUsize::new(0));
    let c = setup(ScriptedJudge::new(calls)).await;
    let n1 = c.add_node(Node::new("entity", "Mimir", "PostgreSQL database server").id("n1")).await.unwrap();
    let n2 = c.add_node(Node::new("entity", "Saga", "wiki server").id("n2")).await.unwrap();
    let mut judge = ScriptedJudge::new(Arc::new(AtomicUsize::new(0)));
    judge.script.insert("answer".into(), Script::Choice(vec![("n1".into(), 0.7), ("n2".into(), 0.2), ("none".into(), 0.1)]));
    let c = Epistia::builder().sqlite(":memory:").namespace("t").judge(judge).build().await.unwrap();
    c.add_node(Node::new("entity", "Mimir", "PostgreSQL database server").id("n1")).await.unwrap();
    c.add_node(Node::new("entity", "Saga", "wiki server").id("n2")).await.unwrap();
    let ra = c.reason("database", ReasonOpts::default()).await.unwrap();
    assert_eq!(ra.answer.value, AnswerValue::Choice("n1".into()));
    assert_eq!(ra.answer.gate, Gate::Accepted); // gap 0.5
    let h1 = ra.hits.iter().find(|h| h.id == "n1").unwrap();
    assert!((h1.p_relevant.unwrap() - 0.7).abs() < 1e-6); // D38: judge-sourced
    assert!(ra.provenance.decision_id.is_some());
    assert!(ra.provenance.node_ids.contains(&"n1".to_string()));
    assert!(ra.pruned.is_empty());
    let _ = (n1, n2);
}

#[tokio::test]
async fn pruning_records_drops_and_keeps_seeds() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut judge = ScriptedJudge::new(calls).small_state(12 * 1024); // budget 8 KiB minus schema margin
    judge.script.insert("answer".into(), Script::Choice(vec![("s0".into(), 0.8), ("none".into(), 0.2)]));
    let c = Epistia::builder().sqlite(":memory:").namespace("t").judge(judge).build().await.unwrap();
    // only s0 matches the query text; the chain pulls the rest into the subgraph
    let filler = "x ".repeat(500); // ~1 KB per node
    let mut ids = Vec::new();
    for i in 0..6 {
        let body = if i == 0 { format!("database {filler}") } else { filler.clone() };
        ids.push(c.add_node(Node::new("entity", format!("s{i}"), &body).id(format!("s{i}"))).await.unwrap());
    }
    let r = c.add_node(Node::new("relation", "runs on", "hosted on").id("r")).await.unwrap();
    for pair in ids.windows(2) {
        c.add_edge(confirmed(&pair[0], &r, &pair[1])).await.unwrap();
    }
    let ra = c.reason_with("database", ReasonOpts::default(), 25, 5).await.unwrap();
    assert!(!ra.pruned.is_empty(), "tight budget must prune");
    // seeds (depth 0) never dropped
    assert!(ra.provenance.node_ids.contains(&"s0".to_string()));
    assert!(!ra.pruned.contains(&"s0".to_string()));
    // farthest ring dropped first
    assert_eq!(ra.pruned[0], "s5");
    // no included edge touches a pruned node
    for e in c.store().resolved_edges_by_ids(&ra.provenance.edge_ids).await.unwrap() {
        assert!(!ra.pruned.contains(&e.src) && !ra.pruned.contains(&e.dst));
    }
}

#[tokio::test]
async fn p4_contradiction_writes_row_deletes_nothing() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut judge = ScriptedJudge::new(calls);
    judge.script.insert("contradicts".into(), Script::Noul(0.97));
    let c = setup(judge).await;
    let a = c.add_node(Node::new("entity", "Mimir", "").id("a")).await.unwrap();
    let b = c.add_node(Node::new("entity", "Saga", "").id("b")).await.unwrap();
    let r = c.add_node(Node::new("relation", "provides", "").id("r")).await.unwrap();
    let e1 = c.add_edge(Edge { id: Some("e1".into()), ..confirmed(&a, &r, &b) }).await.unwrap();
    let e2 = c.add_edge(Edge { id: Some("e2".into()), ..confirmed(&b, &r, &a) }).await.unwrap();
    let (answer, row) = c.contradict(&e1, &e2, ReasonOpts::default()).await.unwrap();
    assert_eq!(answer.value, AnswerValue::Bool(true));
    let row = row.expect("contradiction row written");
    // reversed pair → same row (canonical order)
    let (_, row2) = c.contradict(&e2, &e1, ReasonOpts::default()).await.unwrap();
    assert_eq!(row2.as_deref(), Some(row.as_str()));
    // nothing deleted
    let st = c.store().namespace_stats(c.namespace()).await.unwrap();
    let n: i64 = st.edges_by_status.values().sum();
    assert_eq!(n, 2);
}

#[tokio::test]
async fn d35_guard_refuses_quantified_claims() {
    let calls = Arc::new(AtomicUsize::new(0));
    let c = setup(ScriptedJudge::new(calls.clone())).await;
    let err = c
        .entail_claim(json!("state"), "No two services share an IP address", ReasonOpts::default())
        .await
        .unwrap_err();
    assert!(matches!(err, Error::QuantifiedClaim { .. }));
    assert!(c.entail_claim(json!("state"), "Every host has a name", ReasonOpts::default()).await.is_err());
    // atomic positive claim passes the guard and is judged
    let a = c.entail_claim(json!("state"), "Mimir provides PostgreSQL", ReasonOpts::default()).await.unwrap();
    assert_eq!(a.value, AnswerValue::Bool(true));
    assert_eq!(calls.load(Ordering::SeqCst), 1); // only the atomic claim reached the judge
}

#[tokio::test]
async fn p3_grades_a_path() {
    let calls = Arc::new(AtomicUsize::new(0));
    let c = setup(ScriptedJudge::new(calls)).await;
    let a = c.add_node(Node::new("entity", "A", "").id("a")).await.unwrap();
    let b = c.add_node(Node::new("entity", "B", "").id("b")).await.unwrap();
    let d = c.add_node(Node::new("entity", "C", "").id("c")).await.unwrap();
    let r = c.add_node(Node::new("relation", "runs on", "").id("r")).await.unwrap();
    c.add_edge(confirmed(&a, &r, &b)).await.unwrap();
    c.add_edge(confirmed(&b, &r, &d)).await.unwrap();
    let answer = c.grade_path(&[a, b, d], ReasonOpts::default()).await.unwrap();
    assert_eq!(answer.value, AnswerValue::Score(3.0));
    assert_eq!(answer.gate, Gate::Accepted);
}

#[tokio::test]
async fn p1_state_never_contains_the_edges_under_judgement() {
    // Live finding 2026-11-21: proposed edges in the state read as asserted
    // facts -> circular confirmation. State = nodes + confirmed context only.
    let calls = Arc::new(AtomicUsize::new(0));
    let judge = ScriptedJudge::new(calls);
    let states = judge.states.clone();
    let c = Epistia::builder().sqlite(":memory:").namespace("t").judge(judge).build().await.unwrap();
    let a = c.add_node(Node::new("entity", "A", "").id("a")).await.unwrap();
    let b = c.add_node(Node::new("entity", "B", "").id("b")).await.unwrap();
    let r = c.add_node(Node::new("relation", "runs on", "").id("r")).await.unwrap();
    c.add_edge(Edge { id: Some("e-proposed".into()), ..Edge::proposed(&a, &r, &b) }).await.unwrap();
    c.entail_pending(ReasonOpts::default()).await.unwrap();
    let states = states.lock().unwrap();
    assert_eq!(states.len(), 1);
    let edges = states[0]["edges"].as_array().unwrap();
    assert!(edges.is_empty(), "proposed edge leaked into the state: {edges:?}");
    assert!(states[0]["nodes"].as_array().unwrap().len() >= 3);
}

#[tokio::test]
async fn p1_chunks_when_edges_exceed_max_questions() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut judge = ScriptedJudge::new(calls.clone());
    judge.caps.max_questions = 2; // force splitting 5 edges into chunks of <= 2
    let c = setup(judge).await;
    let a = c.add_node(Node::new("entity", "A", "service A").id("a")).await.unwrap();
    let b = c.add_node(Node::new("entity", "B", "host B").id("b")).await.unwrap();
    let r = c.add_node(Node::new("relation", "runs on", "hosted on").id("r")).await.unwrap();
    for i in 0..5 {
        c.add_edge(Edge { id: Some(format!("e{i}")), ..Edge::proposed(&a, &r, &b) }).await.unwrap();
    }
    let res = c.entail_pending(ReasonOpts::default()).await.unwrap();
    assert_eq!(res.len(), 5);
    assert!(res.iter().all(|e| e.status == EdgeStatus::Confirmed));
    // 5 edges split by half until <= 2 → 3 judge calls (sizes 2, 1, 2 or 2, 2, 1)
    assert!(calls.load(Ordering::SeqCst) >= 3);
}

#[tokio::test]
async fn p1_includes_i11_source_spans_in_judge_state() {
    let calls = Arc::new(AtomicUsize::new(0));
    let judge = ScriptedJudge::new(calls);
    let states = judge.states.clone();
    let c = Epistia::builder().sqlite(":memory:").namespace("t").judge(judge).build().await.unwrap();

    // Include multi-byte UTF-8 chars (→, —, é) to verify safe char-boundary slicing
    let doc = "Intro — résumé. Sindri runs on Mimir (PostgreSQL 192.0.2.55) → verified in prod.";
    let sid = c.add_source("file:///docs/servers.md", Some("text/markdown"), doc).await.unwrap();
    let sindri = c.add_node(Node::new("entity", "Sindri", "VM").id("s").source_id(&sid)).await.unwrap();
    let mimir = c.add_node(Node::new("entity", "Mimir", "DB").id("m").source_id(&sid)).await.unwrap();
    let rel = c.add_node(Node::new("relation", "runs on", "subject hosted on object").id("r")).await.unwrap();
    let pos = doc.find("Sindri").unwrap() as i64;
    c.add_mention(&sindri, &sid, pos, pos + 20).await.unwrap();
    c.add_mention(&mimir, &sid, pos + 15, pos + 40).await.unwrap();
    c.add_edge(Edge::proposed(&sindri, &rel, &mimir)).await.unwrap();

    let res = c.entail_pending(ReasonOpts::default()).await.unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].status, EdgeStatus::Confirmed);

    let states = states.lock().unwrap();
    assert_eq!(states.len(), 1);
    let sources = states[0]["sources"].as_array().expect("I11 sources array in P1 state");
    // Overlapping windows from the same source merged into a single span
    assert_eq!(sources.len(), 1);
    assert_eq!(sources[0]["uri"], "file:///docs/servers.md");
    assert!(sources[0]["text"].as_str().unwrap().contains("PostgreSQL 192.0.2.55"));
}

/// Judge that ranks candidates according to a caller-supplied priority list so
/// multi-round tournament tests can verify that a true winner buried deep in
/// the funnel survives 3+ rounds and wins the calibrated finale.
struct RankingJudge {
    caps: JudgeCaps,
    rank_order: Vec<String>,
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl Judge for RankingJudge {
    fn model(&self) -> &str {
        "ranking-judge"
    }
    async fn caps(&self) -> Result<JudgeCaps> {
        Ok(self.caps.clone())
    }
    async fn ask(&self, state: &Value, questions: &Questions, opts: &ReasonOpts) -> Result<Judgement> {
        budget::check(state, questions, &self.caps)?;
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut answers = BTreeMap::new();
        for (id, q) in questions.iter() {
            let epistia::judge::Question::Choice { options, .. } = q else {
                unreachable!("RankingJudge only expects Choice");
            };
            // Score options by their position in `rank_order` (lower index = higher score)
            let mut weights: Vec<(String, f32)> = options
                .iter()
                .map(|(opt, _)| {
                    if opt == "none" {
                        (opt.clone(), 0.05)
                    } else if let Some(pos) = self.rank_order.iter().position(|x| x == opt) {
                        (opt.clone(), (self.rank_order.len() - pos) as f32 * 2.0)
                    } else {
                        (opt.clone(), 0.2)
                    }
                })
                .collect();
            let sum: f32 = weights.iter().map(|(_, w)| *w).sum::<f32>().max(1e-6);
            let mut probs = BTreeMap::new();
            for (k, w) in weights.drain(..) {
                probs.insert(k, w / sum);
            }
            let mut ranked: Vec<(&String, &f32)> = probs.iter().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(a.1));
            let winner = ranked[0].0.clone();
            let p1 = *ranked[0].1;
            let p2 = ranked.get(1).map(|x| *x.1).unwrap_or(0.0);
            let margin = p1 - p2;
            answers.insert(
                id.clone(),
                Answer {
                    qtype: QType::Choice,
                    value: AnswerValue::Choice(winner),
                    probability: p1,
                    margin,
                    gate: if margin >= opts.margin { Gate::Accepted } else { Gate::BelowMargin },
                    confidence: p1,
                    probabilities: probs,
                    legend: None,
                },
            );
        }
        Ok(Judgement {
            model: self.model().to_string(),
            answers,
            usage: Usage { input_tokens: 100, output_tokens: 0 },
            state_sha256: state_sha256(state),
            raw_request: json!({"state": state, "questions": questions.to_json()}).to_string(),
            raw_response: "{\"answers\": \"ranked\"}".to_string(),
            decision_id: None,
            duration_ms: 0,
            retried: false,
        })
    }
}

#[tokio::test]
async fn p2_flexible_multi_round_tournament_scales_past_two_rounds() {
    // 16 candidates with max_choice = 5 (at most 4 candidates + `none` per call)
    // forces 3 rounds: 16 -> 8 -> 4 -> finale winner `c13` (buried late in funnel).
    let calls = Arc::new(AtomicUsize::new(0));
    let judge = RankingJudge {
        caps: JudgeCaps {
            max_choice: 5,
            min_choice: 2,
            max_score: 10,
            min_score: 2,
            max_state_bytes: 32 * 1024,
            max_batch: 20,
            max_questions: 64,
        },
        rank_order: vec!["c13".into(), "c05".into(), "c09".into(), "c02".into()],
        calls: calls.clone(),
    };
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("t")
        .judge(judge)
        .build()
        .await
        .unwrap();
    for i in 0..16 {
        c.add_node(
            Node::new("concept", format!("Candidate {i:02}"), format!("retrieval technique variant {i}"))
                .id(format!("c{i:02}")),
        )
        .await
        .unwrap();
    }

    let ra = c.reason_with("retrieval technique", ReasonOpts::default(), 16, 1).await.unwrap();
    assert_eq!(ra.answer.value, AnswerValue::Choice("c13".into()));
    assert!(ra.rounds >= 3, "expected >=3 flexible rounds, got {}", ra.rounds);
    assert_eq!(ra.round_decisions.len(), calls.load(Ordering::SeqCst));
    assert_eq!(ra.round_decisions.last(), ra.provenance.decision_id.as_ref());
    // Finale distribution directly compares the surviving finalists including top-3
    assert!(ra.answer.probabilities.contains_key("c13"));
    assert!(ra.answer.probabilities.contains_key("c05"));
    assert!(ra.answer.probabilities.contains_key("c09"));
}

#[tokio::test]
async fn judge_config_max_state_bytes_clamps_runtime_without_overwriting_meta() {
    let mut cfg = epistia::Config::default();
    cfg.apply_env([
        ("EPISTIA_JUDGE_BASE_URL".into(), "http://127.0.0.1:1".into()),
        ("EPISTIA_JUDGE_MODEL".into(), "scripted-judge".into()),
        ("EPISTIA_JUDGE_MAX_STATE_BYTES".into(), "24576".into()),
    ]);
    let calls = Arc::new(AtomicUsize::new(0));
    let judge = ScriptedJudge::new(calls); // reports 128 KiB
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("t")
        .config(cfg)
        .judge(judge)
        .build()
        .await
        .unwrap();

    let effective = c.judge_provider().unwrap().caps().await.unwrap();
    assert_eq!(effective.max_state_bytes, 24_576, "runtime cap must clamp effective max_state_bytes");

    // Underlying cached model caps in `meta` must retain the true 128 KiB model capability
    let cached = c.store().judge_caps("scripted-judge").await.unwrap().unwrap();
    assert_eq!(cached.max_state_bytes, 128 * 1024);
}

#[tokio::test]
async fn p1_corroboration_combines_distinct_sources_and_never_inflates_negatives() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut judge = ScriptedJudge::new(calls.clone());

    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("t")
        .build()
        .await
        .unwrap();
    let a = c.add_node(Node::new("entity", "Mem0", "Memory layer")).await.unwrap();
    let b = c.add_node(Node::new("entity", "Neo4j", "Graph DB")).await.unwrap();
    let rel = c.relation("uses", "Component uses dependency").await.unwrap();

    let s1 = c.store().add_source("paper-1.md", None, "Mem0 mentions Neo4j for storage.").await.unwrap();
    let s2 = c.store().add_source("paper-2.md", None, "Mem0 integrates Neo4j as graph backend.").await.unwrap();
    let s3 = c.store().add_source("paper-3.md", None, "Completely unrelated paper.").await.unwrap();

    let e_pos = c.add_edge(Edge::proposed(&a, &rel, &b)).await.unwrap();
    let e_neg = c.add_edge(Edge::proposed(&b, &rel, &a)).await.unwrap();

    c.store().upsert_edge_evidence("t", epistia::EdgeEvidenceInput {
        edge_id: e_pos.clone(),
        source_id: s1.clone(),
        section: Some("§2".into()),
        quote: Some("Mem0 mentions Neo4j for storage.".into()),
        note: None,
    }).await.unwrap();
    c.store().upsert_edge_evidence("t", epistia::EdgeEvidenceInput {
        edge_id: e_pos.clone(),
        source_id: s2.clone(),
        section: Some("§4".into()),
        quote: Some("Mem0 integrates Neo4j as graph backend.".into()),
        note: None,
    }).await.unwrap();

    for sid in [&s1, &s2, &s3] {
        c.store().upsert_edge_evidence("t", epistia::EdgeEvidenceInput {
            edge_id: e_neg.clone(),
            source_id: sid.clone(),
            section: None,
            quote: None,
            note: None,
        }).await.unwrap();
    }

    // Two moderate positive sources (0.62 + 0.64) -> damped log-odds ~0.715 -> Confirmed!
    judge.script.insert(format!("{e_pos}::{s1}"), Script::Noul(0.62));
    judge.script.insert(format!("{e_pos}::{s2}"), Script::Noul(0.64));
    // Three low/negative sources (0.25, 0.22, 0.28) -> max 0.28 -> Rejected!
    judge.script.insert(format!("{e_neg}::{s1}"), Script::Noul(0.25));
    judge.script.insert(format!("{e_neg}::{s2}"), Script::Noul(0.22));
    judge.script.insert(format!("{e_neg}::{s3}"), Script::Noul(0.28));

    let ents = epistia::reason::entail_selection_with_alpha(
        c.store(),
        &judge,
        "t",
        &[e_pos.clone(), e_neg.clone()],
        &ReasonOpts::default(),
        0.70,
    )
    .await
    .unwrap();
    assert_eq!(ents.len(), 2);

    let pos_row = c.store().get_edge("t", &e_pos).await.unwrap().unwrap();
    assert_eq!(pos_row.status, "confirmed");
    assert!(pos_row.judge_p.unwrap() >= 0.70, "got {:?}", pos_row.judge_p);

    let neg_row = c.store().get_edge("t", &e_neg).await.unwrap().unwrap();
    assert_eq!(neg_row.status, "rejected");
    assert!((neg_row.judge_p.unwrap() - 0.28).abs() < 1e-4, "got {:?}", neg_row.judge_p);

    // Source independence: s1, s2, s3 must be evaluated in separate judge calls (3 calls)
    assert_eq!(calls.load(Ordering::SeqCst), 3);
}


