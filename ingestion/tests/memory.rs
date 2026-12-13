//! Integration tests for Spoor 1 (`remember_structured`) and Spoor 2 (`remember_note`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use epistia::judge::{
    state_sha256, Answer, AnswerValue, Gate, Judge, JudgeCaps, Judgement, QType, Question,
    Questions, Usage,
};
use epistia::{Epistia, Edge, EdgeStatus, Embedder, Node, ReasonOpts, Result as EpistiaResult};
use epistia_ingest::{
    remember_note, remember_structured, Llm, RememberEdgeInput, RememberNodeInput,
    RememberNoteOpts, RememberStructuredOpts,
};
use serde_json::{json, Value};

/// Deterministic vector embedder with scripted cosine geometry so tests control
/// exact tier merges, borderline Kev pairs (0.78..0.88), and related neighbors.
struct ScriptedEmbedder {
    calls: Arc<AtomicUsize>,
}

impl ScriptedEmbedder {
    fn new() -> (Self, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        (Self { calls: Arc::clone(&calls) }, calls)
    }

    fn vec_for(text: &str) -> Vec<f32> {
        let low = text.to_lowercase();
        let raw = if low.contains("personalized pagerank") {
            // Identical vector -> high cosine for Tier A2 substantive-core merge
            vec![1.0, 0.0, 0.0, 0.0]
        } else if low.contains("macmini") {
            vec![0.0, 1.0, 0.0, 0.0]
        } else if low.contains("ollama mac host") {
            // cos([0,1,0,0], [0,0.82,0.572,0]) = 0.82 -> borderline [0.78, 0.88)!
            vec![0.0, 0.82, 0.57236, 0.0]
        } else if low.contains("mimir") {
            vec![0.0, 0.0, 1.0, 0.0]
        } else if low.contains("saga") {
            // cos([0,0,1,0], [0,0,0.82,0.572]) = 0.82 -> borderline, but Kev rejects!
            vec![0.0, 0.0, 0.82, 0.57236]
        } else if low.contains("llamabox") {
            vec![0.0, 0.0, 0.0, 1.0]
        } else {
            vec![0.5, 0.5, 0.5, 0.5]
        };
        let norm = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            raw.into_iter().map(|x| x / norm).collect()
        } else {
            raw
        }
    }
}

#[async_trait]
impl Embedder for ScriptedEmbedder {
    fn model(&self) -> &str {
        "scripted-memory-embed"
    }
    fn dim(&self) -> usize {
        4
    }
    async fn embed(&self, texts: &[String]) -> EpistiaResult<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(texts.iter().map(|t| Self::vec_for(t)).collect())
    }
}

type ScoreFn = Arc<dyn Fn(&str, &str) -> f32 + Send + Sync>;

struct ScriptedJudge {
    handler: ScoreFn,
}

impl ScriptedJudge {
    fn new<F>(f: F) -> Self
    where
        F: Fn(&str, &str) -> f32 + Send + Sync + 'static,
    {
        Self { handler: Arc::new(f) }
    }
}

#[async_trait]
impl Judge for ScriptedJudge {
    fn model(&self) -> &str {
        "kev-mock"
    }
    async fn caps(&self) -> EpistiaResult<JudgeCaps> {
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
    async fn ask(
        &self,
        state: &Value,
        questions: &Questions,
        opts: &ReasonOpts,
    ) -> EpistiaResult<Judgement> {
        let mut answers = BTreeMap::new();
        for (qid, q) in questions.iter() {
            let prompt = match q {
                Question::Noul { instructions, .. } => instructions.as_str(),
                Question::Choice { instructions, .. } => instructions.as_str(),
                Question::Score { instructions, .. } => instructions.as_str(),
            };
            let p_true = (self.handler)(qid.as_str(), prompt);
            let val = p_true > 0.5;
            let prob = if val { p_true } else { 1.0 - p_true };
            let m = (p_true - 0.5).abs();
            let gate = if m >= opts.margin {
                Gate::Accepted
            } else {
                Gate::BelowMargin
            };
            let mut probs = BTreeMap::new();
            probs.insert("true".into(), p_true);
            probs.insert("false".into(), 1.0 - p_true);
            answers.insert(
                qid.clone(),
                Answer {
                    qtype: QType::Noul,
                    value: AnswerValue::Bool(val),
                    probability: prob,
                    margin: m,
                    gate,
                    confidence: prob,
                    probabilities: probs,
                    legend: None,
                },
            );
        }
        Ok(Judgement {
            decision_id: None,
            state_sha256: state_sha256(state),
            model: "kev-mock".into(),
            answers,
            usage: Usage::default(),
            duration_ms: 1,
            retried: false,
            raw_request: "{}".into(),
            raw_response: "{}".into(),
        })
    }
}

struct MockMemoryLlm {
    prompts_seen: Arc<Mutex<Vec<String>>>,
    reply: String,
}

#[async_trait]
impl Llm for MockMemoryLlm {
    fn model(&self) -> &str {
        "mock-memory-llm"
    }
    async fn complete(&self, _system: &str, user: &str) -> Result<String, String> {
        self.prompts_seen.lock().unwrap().push(user.to_string());
        Ok(self.reply.clone())
    }
}

#[tokio::test]
async fn remember_structured_semantic_dedup_tier_kev_borderline_and_related() {
    let (emb, embed_calls) = ScriptedEmbedder::new();
    let judge = ScriptedJudge::new(|qid, prompt| {
        if qid.starts_with("same_") {
            // Confirm MacMini <-> Ollama Mac Host, reject Mimir <-> Saga
            if prompt.contains("Ollama Mac Host") && prompt.contains("MacMini") {
                0.94
            } else {
                0.08
            }
        } else {
            0.95
        }
    });

    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("mem")
        .embedder(emb)
        .judge(judge)
        .build()
        .await
        .unwrap();

    // Seed canonical existing entities
    let ppr_id = c
        .add_node(Node::new("topic", "Personalized PageRank", "Graph random walk ranking"))
        .await
        .unwrap();
    let mac_id = c
        .add_node(Node::new("topic", "MacMini", "Homelab Apple Silicon inference server"))
        .await
        .unwrap();
    let mimir_id = c
        .add_node(Node::new("topic", "Mimir", "PostgreSQL primary server"))
        .await
        .unwrap();
    let calls_after_seed = embed_calls.load(Ordering::SeqCst);

    // Remember 3 incoming nodes in one batch:
    // 1) "Personalized PageRank Algorithm" -> deterministic Tier A2 semantic merge into `ppr_id`
    // 2) "Ollama Mac Host" -> borderline cosine 0.82 vs `MacMini`, Kev approves -> `kev_verified` merge!
    // 3) "Saga" -> borderline cosine 0.82 vs `Mimir`, Kev rejects -> stays distinct + surfaced in `related_existing_nodes`!
    let nodes = vec![
        RememberNodeInput {
            kind: "topic".into(),
            label: "Personalized PageRank Algorithm".into(),
            body: "Personalized PageRank algorithm used for multi-hop retrieval".into(),
            layer: None,
            props: None,
            quote: None,
        },
        RememberNodeInput {
            kind: "topic".into(),
            label: "Ollama Mac Host".into(),
            body: "Ollama Mac host running local models".into(),
            layer: None,
            props: None,
            quote: None,
        },
        RememberNodeInput {
            kind: "topic".into(),
            label: "Saga".into(),
            body: "Saga wiki server on separate host".into(),
            layer: None,
            props: None,
            quote: None,
        },
    ];

    let opts = RememberStructuredOpts {
        verify: true,
        kev_borderline_dedup: true,
        ..Default::default()
    };
    let rep = remember_structured(&c, &nodes, &[], &opts).await.unwrap();

    // Exactly ONE batched embed call (no double-embedding on preembedded insert!)
    assert_eq!(embed_calls.load(Ordering::SeqCst) - calls_after_seed, 1);
    assert_eq!(rep.nodes_semantically_merged, 2);
    assert_eq!(rep.nodes_created, 1);

    let ppr_merge = rep
        .merged_nodes
        .iter()
        .find(|m| m.input_label == "Personalized PageRank Algorithm")
        .expect("tier merge missing");
    assert_eq!(ppr_merge.canonical_id, ppr_id);
    assert_eq!(ppr_merge.via, "semantic_tier");

    let mac_merge = rep
        .merged_nodes
        .iter()
        .find(|m| m.input_label == "Ollama Mac Host")
        .expect("kev borderline merge missing");
    assert_eq!(mac_merge.canonical_id, mac_id);
    assert_eq!(mac_merge.via, "kev_verified");

    // Saga stays distinct AND surfaces Mimir in `related_existing_nodes` without inventing fake edges
    let saga_ref = rep.nodes.iter().find(|n| n.label == "Saga").unwrap();
    assert!(!saga_ref.merged);
    assert_ne!(saga_ref.id, mimir_id);
    assert!(
        rep.related_existing_nodes
            .iter()
            .any(|r| r.for_label == "Saga" && r.existing_id == mimir_id),
        "expected Mimir in related_existing_nodes: {:?}",
        rep.related_existing_nodes
    );
    assert!(
        c.store()
            .resolved_edges_for_node("mem", &saga_ref.id)
            .await
            .unwrap()
            .is_empty(),
        "must never invent speculative cosine edges"
    );
}

#[tokio::test]
async fn remember_structured_corroboration_and_same_src_rel_p4_conflict() {
    let judge = ScriptedJudge::new(|qid, prompt| {
        if qid == "contradicts" || prompt.to_lowercase().contains("contradict") {
            0.96
        } else {
            0.92
        }
    });
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("mem")
        .judge(judge)
        .build()
        .await
        .unwrap();

    // 1. Seed initial confirmed fact: Kev --[runs_on]--> MacMini
    let kev_id = c.add_node(Node::new("topic", "Kev", "Decision judge")).await.unwrap();
    let mac_id = c.add_node(Node::new("topic", "MacMini", "Host .29")).await.unwrap();
    let rel_id = c.relation("runs_on", "Service is hosted on server").await.unwrap();
    let old_eid = c
        .add_edge(Edge {
            status: EdgeStatus::Confirmed,
            ..Edge::proposed(&kev_id, &rel_id, &mac_id)
        })
        .await
        .unwrap();

    // 2. Corroborate same relation from a second source -> no duplicate edge!
    let corrob = remember_structured(
        &c,
        &[],
        &[RememberEdgeInput {
            src: "Kev".into(),
            rel_label: "runs_on".into(),
            rel_body: Some("Service is hosted on server".into()),
            note: Some("Confirmed in inventory".into()),
            quote: Some("Kev runs on MacMini.".into()),
            valid_from: None,
            valid_until: None,
            layer: None,
            props: None,
            dst: "MacMini".into(),
        }],
        &RememberStructuredOpts {
            source_uri: "mcp://session/corrob".into(),
            source_text: Some("Kev runs on MacMini.".into()),
            verify: false,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(corrob.edges_proposed, 0);
    assert_eq!(corrob.edges_corroborated, 1);
    assert_eq!(corrob.corroborated_edge_ids, vec![old_eid.clone()]);

    // 3. New conflicting host: Kev --[runs_on]--> LlamaBox (different dst, same src+rel!)
    let moved = remember_structured(
        &c,
        &[RememberNodeInput {
            kind: "topic".into(),
            label: "LlamaBox".into(),
            body: "GPU server .38".into(),
            layer: None,
            props: None,
            quote: None,
        }],
        &[RememberEdgeInput {
            src: "Kev".into(),
            rel_label: "runs_on".into(),
            rel_body: Some("Service is hosted on server".into()),
            note: Some("Moved to .38".into()),
            quote: Some("Kev now runs on LlamaBox.".into()),
            valid_from: Some("2026-12-06".into()),
            valid_until: None,
            layer: None,
            props: None,
            dst: "LlamaBox".into(),
        }],
        &RememberStructuredOpts {
            source_uri: "mcp://session/move".into(),
            source_text: Some("Kev now runs on LlamaBox.".into()),
            verify: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();

    assert_eq!(moved.edges_proposed, 1);
    assert_eq!(moved.contradictions.len(), 1);
    assert_eq!(moved.contradictions[0].scope, "same_src_rel");
    assert_eq!(moved.contradictions[0].existing_edge_id, old_eid);
    assert!(moved.contradictions[0].contradiction_id.is_some());

    // Old edge MUST NOT be silently auto-superseded — stays confirmed until explicit resolve!
    let old_after = c.store().get_edge("mem", &old_eid).await.unwrap().unwrap();
    assert_eq!(old_after.status, "confirmed");
}

#[tokio::test]
async fn remember_note_injects_graph_context_and_surfaces_same_src_rel_conflict() {
    let judge = ScriptedJudge::new(|_, _| 0.94);
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("mem")
        .judge(judge)
        .build()
        .await
        .unwrap();

    let kev_id = c.add_node(Node::new("topic", "Kev", "Decision judge")).await.unwrap();
    let mac_id = c.add_node(Node::new("topic", "MacMini", "Host .29")).await.unwrap();
    let rel_id = c.relation("runs_on", "Service is hosted on server").await.unwrap();
    let old_eid = c
        .add_edge(Edge {
            status: EdgeStatus::Confirmed,
            ..Edge::proposed(&kev_id, &rel_id, &mac_id)
        })
        .await
        .unwrap();

    let prompts_seen = Arc::new(Mutex::new(Vec::new()));
    let llm = MockMemoryLlm {
        prompts_seen: Arc::clone(&prompts_seen),
        reply: json!({
            "nodes": [
                {"kind": "topic", "label": "LlamaBox", "body": "Dedicated inference server at .38", "quote": "Kev draait vanaf vandaag op LlamaBox (.38)."}
            ],
            "edges": [
                {
                    "src": "Kev",
                    "rel_label": "runs_on",
                    "rel_body": "Service is hosted on server",
                    "note": "Migrated to .38",
                    "quote": "Kev draait vanaf vandaag op LlamaBox (.38).",
                    "valid_from": "2026-12-06",
                    "dst": "LlamaBox"
                }
            ]
        })
        .to_string(),
    };

    let rep = remember_note(
        &c,
        &llm,
        "Kev draait vanaf vandaag op LlamaBox (.38).",
        &RememberNoteOpts {
            source_uri: "mcp://session/2026-12-06/move-kev".into(),
            reference_date: Some("2026-12-06".into()),
            verify: true,
            link_variants: false,
            ..Default::default()
        },
    )
    .await
    .unwrap();

    assert_eq!(rep.mode, "single_note");
    assert_eq!(rep.reference_date, "2026-12-06");
    assert_eq!(rep.extracted_nodes, 1);
    assert_eq!(rep.extracted_edges, 1);
    assert_eq!(rep.report.nodes_created, 1);
    assert_eq!(rep.report.edges_proposed, 1);
    assert_eq!(rep.report.contradictions.len(), 1);
    assert_eq!(rep.report.contradictions[0].scope, "same_src_rel");
    assert_eq!(rep.report.contradictions[0].existing_edge_id, old_eid);

    // Verify existing graph context & reference_date were injected into the LLM prompt!
    {
        let seen = prompts_seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert!(seen[0].contains("Kev"), "context must include existing node Kev");
        assert!(seen[0].contains("runs_on"), "context must include known relation runs_on");
        assert!(seen[0].contains("2026-12-06"), "prompt must include reference_date");
    }

    // Verify old edge remained untouched (no silent overwrite)
    let old_edge = c.store().get_edge("mem", &old_eid).await.unwrap().unwrap();
    assert_eq!(old_edge.status, "confirmed");
}

struct BatchSpyJudge {
    max_questions: Arc<AtomicUsize>,
    same_calls: Arc<AtomicUsize>,
    p4_calls: Arc<AtomicUsize>,
    handler: ScoreFn,
}

#[async_trait]
impl Judge for BatchSpyJudge {
    fn model(&self) -> &str {
        "kev-batch-spy"
    }
    async fn caps(&self) -> EpistiaResult<JudgeCaps> {
        Ok(JudgeCaps {
            max_choice: 32,
            min_choice: 2,
            max_score: 10,
            min_score: 2,
            max_state_bytes: 32_768,
            max_batch: 20,
            max_questions: self.max_questions.load(Ordering::SeqCst) as u16,
        })
    }
    async fn ask(
        &self,
        state: &Value,
        questions: &Questions,
        opts: &ReasonOpts,
    ) -> EpistiaResult<Judgement> {
        let has_same = questions.iter().any(|(q, _)| q.starts_with("same_"));
        let has_p4 = questions
            .iter()
            .any(|(q, _)| q.starts_with("contradicts"));
        if has_same {
            self.same_calls.fetch_add(1, Ordering::SeqCst);
        }
        if has_p4 {
            self.p4_calls.fetch_add(1, Ordering::SeqCst);
        }
        let mut answers = BTreeMap::new();
        for (qid, q) in questions.iter() {
            let prompt = match q {
                Question::Noul { instructions, .. } => instructions.as_str(),
                Question::Choice { instructions, .. } => instructions.as_str(),
                Question::Score { instructions, .. } => instructions.as_str(),
            };
            let p_true = (self.handler)(qid.as_str(), prompt);
            let val = p_true > 0.5;
            let prob = if val { p_true } else { 1.0 - p_true };
            let m = (p_true - 0.5).abs();
            let gate = if m >= opts.margin {
                Gate::Accepted
            } else {
                Gate::BelowMargin
            };
            let mut probs = BTreeMap::new();
            probs.insert("true".into(), p_true);
            probs.insert("false".into(), 1.0 - p_true);
            answers.insert(
                qid.clone(),
                Answer {
                    qtype: QType::Noul,
                    value: AnswerValue::Bool(val),
                    probability: prob,
                    margin: m,
                    gate,
                    confidence: prob,
                    probabilities: probs,
                    legend: None,
                },
            );
        }
        Ok(Judgement {
            decision_id: None,
            state_sha256: state_sha256(state),
            model: "kev-batch-spy".into(),
            answers,
            usage: Usage::default(),
            duration_ms: 1,
            retried: false,
            raw_request: "{}".into(),
            raw_response: "{}".into(),
        })
    }
}

#[tokio::test]
async fn remember_structured_merges_props_chunks_borderline_and_batches_hub_p4() {
    let (emb, _) = ScriptedEmbedder::new();
    let max_questions = Arc::new(AtomicUsize::new(1));
    let same_calls = Arc::new(AtomicUsize::new(0));
    let p4_calls = Arc::new(AtomicUsize::new(0));
    let judge = BatchSpyJudge {
        max_questions: Arc::clone(&max_questions),
        same_calls: Arc::clone(&same_calls),
        p4_calls: Arc::clone(&p4_calls),
        handler: Arc::new(|qid, prompt| {
            if qid.starts_with("same_") {
                if prompt.contains("Ollama Mac Host") && prompt.contains("MacMini") {
                    0.94
                } else {
                    0.07
                }
            } else {
                0.95
            }
        }),
    };

    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("mem")
        .embedder(emb)
        .judge(judge)
        .build()
        .await
        .unwrap();

    let kev_id = c
        .add_node(
            Node::new("topic", "Kev", "Decision judge")
                .props(json!({ "role": "judge", "tier": "old" })),
        )
        .await
        .unwrap();
    let mac_id = c
        .add_node(Node::new("topic", "MacMini", "Host .29"))
        .await
        .unwrap();
    let mimir_id = c
        .add_node(Node::new("topic", "Mimir", "Host .55"))
        .await
        .unwrap();
    let h1 = c.add_node(Node::new("topic", "HostA", "Worker A")).await.unwrap();
    let h2 = c.add_node(Node::new("topic", "HostB", "Worker B")).await.unwrap();
    let h3 = c.add_node(Node::new("topic", "HostC", "Worker C")).await.unwrap();
    let rel = c
        .relation("runs_on", "Service is hosted on server")
        .await
        .unwrap();
    for dst in [&h1, &h2, &h3] {
        c.add_edge(Edge {
            status: EdgeStatus::Confirmed,
            ..Edge::proposed(&kev_id, &rel, dst)
        })
        .await
        .unwrap();
    }

    // Part A (max_questions=1):
    // - Reuses Kev & RFC-7396 merges props (props_merged == true)
    // - Ollama Mac Host vs MacMini (0.82 -> Kev accepts -> merged, props merged onto MacMini)
    // - Saga (#1) vs Mimir (0.82 -> Kev rejects -> creates new Saga node)
    // - Saga (#2) in same batch deduplicates AFTER Stage B Kev resolution & merges props!
    let rep1 = remember_structured(
        &c,
        &[
            RememberNodeInput {
                kind: "topic".into(),
                label: "Kev".into(),
                body: "Decision judge".into(),
                layer: None,
                props: Some(json!({ "tier": "prod", "gpu": "rtx" })),
                quote: None,
            },
            RememberNodeInput {
                kind: "topic".into(),
                label: "Ollama Mac Host".into(),
                body: "Host .29".into(),
                layer: None,
                props: Some(json!({ "ip": "192.0.2.29" })),
                quote: None,
            },
            RememberNodeInput {
                kind: "topic".into(),
                label: "Saga".into(),
                body: "Edge compute box".into(),
                layer: None,
                props: Some(json!({ "env": "staging" })),
                quote: None,
            },
            RememberNodeInput {
                kind: "topic".into(),
                label: "Saga".into(),
                body: "Edge compute box duplicate in batch".into(),
                layer: None,
                props: Some(json!({ "owner": "ops" })),
                quote: None,
            },
        ],
        &[],
        &RememberStructuredOpts {
            source_uri: "mcp://session/batch-a".into(),
            verify: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();

    assert_eq!(
        same_calls.load(Ordering::SeqCst),
        2,
        "2 borderline pairs with max_questions=1 must chunk into 2 judge calls"
    );
    assert_eq!(rep1.nodes_created, 1, "only 1 new Saga node should be created");
    assert_eq!(rep1.nodes_reused, 2, "Kev + intra-batch Saga #2 should count as reused");
    assert_eq!(rep1.nodes_semantically_merged, 1, "Ollama Mac Host -> MacMini should count as semantically merged");
    assert!(rep1.nodes[0].props_merged);
    assert!(rep1.nodes[1].props_merged);

    let kev_after = c.store().get_node("mem", &kev_id).await.unwrap().unwrap();
    assert_eq!(
        kev_after.props,
        Some(json!({ "role": "judge", "tier": "prod", "gpu": "rtx" }))
    );
    let mac_after = c.store().get_node("mem", &mac_id).await.unwrap().unwrap();
    assert_eq!(mac_after.props, Some(json!({ "ip": "192.0.2.29" })));
    let saga_id = &rep1.nodes[2].id;
    assert_ne!(saga_id, &mimir_id);
    assert_eq!(rep1.nodes[3].id, *saga_id);
    let saga_after = c.store().get_node("mem", saga_id).await.unwrap().unwrap();
    assert_eq!(
        saga_after.props,
        Some(json!({ "env": "staging", "owner": "ops" }))
    );

    // Part B (fresh graph with max_questions=64): P4 against 3 existing Kev --[runs_on]--> HostA/B/C
    // runs in 1 batched C1 call
    let (emb_b, _) = ScriptedEmbedder::new();
    let p4_calls_b = Arc::new(AtomicUsize::new(0));
    let judge_b = BatchSpyJudge {
        max_questions: Arc::new(AtomicUsize::new(64)),
        same_calls: Arc::new(AtomicUsize::new(0)),
        p4_calls: Arc::clone(&p4_calls_b),
        handler: Arc::new(|_, _| 0.95),
    };
    let c2 = Epistia::builder()
        .sqlite(":memory:")
        .namespace("mem")
        .embedder(emb_b)
        .judge(judge_b)
        .build()
        .await
        .unwrap();
    let kev2 = c2
        .add_node(Node::new("topic", "Kev", "Decision judge"))
        .await
        .unwrap();
    let b1 = c2.add_node(Node::new("topic", "HostA", "Worker A")).await.unwrap();
    let b2 = c2.add_node(Node::new("topic", "HostB", "Worker B")).await.unwrap();
    let b3 = c2.add_node(Node::new("topic", "HostC", "Worker C")).await.unwrap();
    let rel2 = c2
        .relation("runs_on", "Service is hosted on server")
        .await
        .unwrap();
    for dst in [&b1, &b2, &b3] {
        c2.add_edge(Edge {
            status: EdgeStatus::Confirmed,
            ..Edge::proposed(&kev2, &rel2, dst)
        })
        .await
        .unwrap();
    }

    let rep2 = remember_structured(
        &c2,
        &[RememberNodeInput {
            kind: "topic".into(),
            label: "LlamaBox".into(),
            body: "Dedicated inference server at .38".into(),
            layer: None,
            props: None,
            quote: None,
        }],
        &[RememberEdgeInput {
            src: "Kev".into(),
            rel_label: "runs_on".into(),
            rel_body: Some("Service is hosted on server".into()),
            note: Some("Moved to .38".into()),
            quote: Some("Kev moved to LlamaBox.".into()),
            valid_from: Some("2026-12-06".into()),
            valid_until: None,
            layer: None,
            props: None,
            dst: "LlamaBox".into(),
        }],
        &RememberStructuredOpts {
            source_uri: "mcp://session/batch-b".into(),
            source_text: Some("Kev moved to LlamaBox.".into()),
            verify: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();

    assert_eq!(rep2.contradictions.len(), 3);
    assert_eq!(
        p4_calls_b.load(Ordering::SeqCst),
        1,
        "all 3 P4 pairs must execute in 1 batched C1 call"
    );
}

#[tokio::test]
async fn remember_note_oversized_fallback_runs_p1_p4_and_populates_verify_counts() {
    let (emb, _) = ScriptedEmbedder::new();
    let judge = ScriptedJudge::new(|_, _| 0.94);
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("mem")
        .embedder(emb)
        .judge(judge)
        .build()
        .await
        .unwrap();

    let kev_id = c.add_node(Node::new("topic", "Kev", "Decision judge")).await.unwrap();
    let mac_id = c.add_node(Node::new("topic", "MacMini", "Host .29")).await.unwrap();
    let rel_id = c.relation("runs_on", "Service is hosted on server").await.unwrap();
    c.add_edge(Edge {
        status: EdgeStatus::Confirmed,
        ..Edge::proposed(&kev_id, &rel_id, &mac_id)
    })
    .await
    .unwrap();

    let filler = "Operational telemetry log entry for cluster migration analysis.\n".repeat(80);
    let big_note = format!(
        "# Infrastructure Update\n\nKev draait vanaf vandaag op LlamaBox.\n\n{filler}"
    );
    assert!(big_note.chars().count() > 4500);

    let llm = MockMemoryLlm {
        prompts_seen: Arc::new(Mutex::new(Vec::new())),
        reply: json!({
            "nodes": [
                {"kind": "topic", "label": "LlamaBox", "body": "Dedicated inference server", "quote": "Kev draait vanaf vandaag op LlamaBox."}
            ],
            "edges": [
                {
                    "src": "Kev",
                    "rel_label": "runs_on",
                    "rel_body": "Service is hosted on server",
                    "note": "Migrated",
                    "quote": "Kev draait vanaf vandaag op LlamaBox.",
                    "dst": "LlamaBox"
                }
            ]
        })
        .to_string(),
    };

    let rep = remember_note(
        &c,
        &llm,
        &big_note,
        &RememberNoteOpts {
            source_uri: "mcp://session/big-note".into(),
            reference_date: Some("2026-12-06".into()),
            verify: true,
            link_variants: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();

    assert_eq!(rep.mode, "multi_unit_document");
    assert!(!rep.report.entailments.is_empty());
    assert!(!rep.report.contradictions.is_empty());
}
