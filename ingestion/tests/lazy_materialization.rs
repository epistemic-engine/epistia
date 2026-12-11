//! Acceptance tests for Optional 3-Tier Epistemic Triage & Lazy/Eager Per-Node Materialization.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use epistia::{
    Answer, AnswerValue, EdgeStatus, Embedder, Epistia, Gate, Judge, JudgeCaps, Judgement, Node,
    QType, Questions, ReasonOpts,
};
use epistia_ingest::{
    ingest_structured, materialize_nodes_with_progress, promote_nodes, triage_nodes_with_progress,
    Llm, MaterializeOpts, StructuredEvalMode, StructuredFormat, StructuredIngestOpts, TriageMode,
    TriageOpts, TriageTier,
};
use serde_json::{json, Value};

struct CountingEmbedder {
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl Embedder for CountingEmbedder {
    fn model(&self) -> &str {
        "counting-embed"
    }
    fn dim(&self) -> usize {
        4
    }
    async fn embed(&self, texts: &[String]) -> epistia::Result<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(texts
            .iter()
            .map(|t| {
                // Deterministic content-derived 4D unit vector so distinct labels
                // stay well-separated regardless of concurrent batch scheduling.
                let mut h: u64 = 0xcbf29ce484222325;
                for b in t.as_bytes() {
                    h ^= u64::from(*b);
                    h = h.wrapping_mul(0x100000001b3);
                }
                let raw = [
                    (((h & 0xffff) as f32) / 32768.0) - 1.0,
                    ((((h >> 16) & 0xffff) as f32) / 32768.0) - 1.0,
                    ((((h >> 32) & 0xffff) as f32) / 32768.0) - 1.0,
                    ((((h >> 48) & 0xffff) as f32) / 32768.0) - 1.0,
                ];
                let norm = raw.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                raw.iter().map(|v| v / norm).collect()
            })
            .collect())
    }
}

struct MockTriageJudge {
    calls: Arc<AtomicUsize>,
    /// Label substring -> (bool_answer, probability, margin, gate)
    rules: Vec<(String, bool, f32, f32, Gate)>,
}

#[async_trait]
impl Judge for MockTriageJudge {
    fn model(&self) -> &str {
        "mock-triage-judge"
    }
    async fn caps(&self) -> epistia::Result<JudgeCaps> {
        Ok(JudgeCaps {
            max_choice: 32,
            min_choice: 2,
            max_score: 10,
            min_score: 1,
            max_state_bytes: 32_000,
            max_batch: 16,
            max_questions: 16,
        })
    }
    async fn ask(
        &self,
        state: &Value,
        questions: &Questions,
        _opts: &ReasonOpts,
    ) -> epistia::Result<Judgement> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let q_json = questions.to_json();
        let mut answers: BTreeMap<String, Answer> = BTreeMap::new();
        let candidates = state.get("candidates").and_then(Value::as_array);
        if let Some(map) = q_json.as_object() {
            for (qid, qdef) in map {
                let prompt = qdef["instructions"].as_str().unwrap_or("");
                let label = candidates
                    .and_then(|arr| {
                        arr.iter()
                            .find(|c| c.get("key").and_then(Value::as_str) == Some(qid.as_str()))
                            .and_then(|c| c.get("label").and_then(Value::as_str))
                    })
                    .unwrap_or(prompt);

                let mut matched = None;
                for (needle, b, p, m, g) in &self.rules {
                    if label.contains(needle) {
                        matched = Some((*b, *p, *m, *g));
                        break;
                    }
                }
                let (b, p, m, g) = matched.unwrap_or((true, 0.92, 0.84, Gate::Accepted));
                let mut probs = BTreeMap::new();
                let p_true = if b { p } else { 1.0 - p };
                probs.insert("true".into(), p_true);
                probs.insert("false".into(), 1.0 - p_true);
                answers.insert(
                    qid.clone(),
                    Answer {
                        qtype: QType::Noul,
                        value: AnswerValue::Bool(b),
                        probability: p,
                        margin: m,
                        gate: g,
                        confidence: p,
                        probabilities: probs,
                        legend: None,
                    },
                );
            }
        }
        Ok(Judgement {
            model: self.model().into(),
            answers,
            usage: Default::default(),
            state_sha256: "mock-state-sha256".into(),
            raw_request: json!({"state": state, "questions": q_json}).to_string(),
            raw_response: "{}".into(),
            decision_id: None,
            duration_ms: 2,
            retried: false,
        })
    }
}

struct MockMaterializeLlm {
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl Llm for MockMaterializeLlm {
    fn model(&self) -> &str {
        "mock-materialize-llm"
    }
    async fn complete(&self, system: &str, user: &str) -> Result<String, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        // Structured dataset evaluator prompt vs standard text extraction prompt
        if system.contains("data-schema analyst") {
            return Ok(json!({
                "summary": "Dataset tracking annual regional rates with provisional 2026 values.",
                "caveats": ["2026 values are provisional."],
                "related_existing_concepts": []
            })
            .to_string());
        }
        // Extract entity & edge specific to the article mentioned in `user`
        let tag = if user.contains("Article A") {
            ("Rule A", "Target A", "applies_to", "Article A applies to Target A.")
        } else if user.contains("Article B") {
            ("Rule B", "Target B", "applies_to", "Article B applies to Target B.")
        } else {
            ("Rule C", "Target C", "applies_to", "Article C applies to Target C.")
        };
        Ok(json!({
            "nodes": [
                { "kind": "concept", "label": tag.0, "body": format!("Extracted concept {}.", tag.0) },
                { "kind": "concept", "label": tag.1, "body": format!("Extracted target {}.", tag.1) }
            ],
            "edges": [
                {
                    "src": tag.0,
                    "dst": tag.1,
                    "rel_label": tag.2,
                    "rel_body": "Subject applies to object.",
                    "quote": tag.3
                }
            ]
        })
        .to_string())
    }
}

#[tokio::test]
async fn three_tier_triage_partitions_caches_preserves_manual_and_supports_eager_mode() {
    let embed_calls = Arc::new(AtomicUsize::new(0));
    let judge_calls = Arc::new(AtomicUsize::new(0));

    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("triage_test")
        .embedder(CountingEmbedder {
            calls: embed_calls.clone(),
        })
        .judge(MockTriageJudge {
            calls: judge_calls.clone(),
            rules: vec![
                ("Core Tax".into(), true, 0.91, 0.82, Gate::Accepted),
                ("Borderline Camper".into(), true, 0.56, 0.12, Gate::BelowMargin),
                ("Maritime Vessels".into(), false, 0.94, 0.88, Gate::Accepted),
            ],
        })
        .build()
        .await
        .unwrap();

    let n_eager = c
        .add_node(Node::new("article", "Core Tax", "Primary rate schedule for passenger vehicles."))
        .await
        .unwrap();
    let n_defer = c
        .add_node(Node::new("article", "Borderline Camper", "Special camper conversion requirements."))
        .await
        .unwrap();
    let n_out = c
        .add_node(Node::new("article", "Maritime Vessels", "Rules exclusively for ocean-going ships."))
        .await
        .unwrap();

    let ids = vec![n_eager.clone(), n_defer.clone(), n_out.clone()];
    let embed_before_triage = embed_calls.load(Ordering::SeqCst);

    // 1. First 3-tier Lazy triage run
    let opts = TriageOpts {
        scope_context: "Passenger vehicle tax calculation rules".into(),
        mode: TriageMode::Lazy,
        ..Default::default()
    };
    let rep1 = triage_nodes_with_progress(&c, &ids, &opts, |_| {}).await.unwrap();
    assert_eq!(rep1.eager_ids, vec![n_eager.clone()]);
    assert_eq!(rep1.deferred_ids, vec![n_defer.clone()]);
    assert_eq!(rep1.out_of_scope_ids, vec![n_out.clone()]);
    assert_eq!(judge_calls.load(Ordering::SeqCst), 1);
    // Persisting triage metadata into node.props MUST trigger 0 embedder calls!
    assert_eq!(
        embed_calls.load(Ordering::SeqCst),
        embed_before_triage,
        "triage prop writes must incur 0 embedder calls"
    );

    let stored_defer = c.store().get_node("triage_test", &n_defer).await.unwrap().unwrap();
    let dp = stored_defer.props.as_ref().unwrap();
    assert_eq!(dp["materialization_state"], "deferred");
    assert_eq!(dp["triage_tier"], "deferred");
    assert_eq!(dp["triage_source"], "jev");

    // 2. Second run with unchanged scope_context => 100% cached, 0 Judge calls
    let rep2 = triage_nodes_with_progress(&c, &ids, &opts, |_| {}).await.unwrap();
    assert_eq!(rep2.skipped_cached, 3);
    assert_eq!(judge_calls.load(Ordering::SeqCst), 1);

    // 3. Manual promotion via 0-LLM promote_nodes survives scope change!
    let promoted = promote_nodes(&c, std::slice::from_ref(&n_defer), TriageTier::Eager, "manual", Some("User needs camper rules"))
        .await
        .unwrap();
    assert_eq!(promoted, 1);
    assert_eq!(embed_calls.load(Ordering::SeqCst), embed_before_triage);

    let new_scope_opts = TriageOpts {
        scope_context: "Updated vehicle scope v2".into(),
        mode: TriageMode::Lazy,
        ..Default::default()
    };
    let rep3 = triage_nodes_with_progress(&c, &ids, &new_scope_opts, |_| {}).await.unwrap();
    assert_eq!(rep3.skipped_manual, 1);
    assert!(rep3.eager_ids.contains(&n_defer), "manual promotion must survive automatic re-triage");
    assert_eq!(judge_calls.load(Ordering::SeqCst), 2);

    // 4. Optional full Eager mode incurs 0 additional Judge calls
    let eager_opts = TriageOpts {
        scope_context: "Full eager scope".into(),
        mode: TriageMode::Eager,
        ..Default::default()
    };
    let rep4 = triage_nodes_with_progress(&c, &ids, &eager_opts, |_| {}).await.unwrap();
    assert_eq!(rep4.eager_ids.len(), 3);
    assert!(rep4.deferred_ids.is_empty());
    assert!(rep4.out_of_scope_ids.is_empty());
    assert_eq!(judge_calls.load(Ordering::SeqCst), 2, "Eager mode must make 0 Judge calls");
}

#[tokio::test]
async fn per_node_materialization_preserves_siblings_promotes_on_demand_skips_unchanged_and_handles_structured() {
    let llm_calls = Arc::new(AtomicUsize::new(0));
    let judge_calls = Arc::new(AtomicUsize::new(0));
    let llm = MockMaterializeLlm {
        calls: llm_calls.clone(),
    };

    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("mat_test")
        .judge(MockTriageJudge {
            calls: judge_calls.clone(),
            rules: vec![],
        })
        .build()
        .await
        .unwrap();

    let n_a = c
        .add_node(Node::new("article", "Article A", "Article A applies to Target A."))
        .await
        .unwrap();
    let n_b = c
        .add_node(Node::new("article", "Article B", "Article B applies to Target B."))
        .await
        .unwrap();
    let n_c = c
        .add_node(Node::new("article", "Article C", "Article C applies to Target C."))
        .await
        .unwrap();

    // Mark C as deferred; leave A and B completely untriaged (proving eager usage without triage!)
    promote_nodes(&c, std::slice::from_ref(&n_c), TriageTier::Deferred, "jev", Some("Borderline"))
        .await
        .unwrap();

    let mat_opts = MaterializeOpts {
        target_layer: "knowledge".into(),
        concurrency: 2,
        entail: true,
        ..Default::default()
    };

    // 1. Eagerly materialize [A, B] directly without running triage first
    let rep_ab = materialize_nodes_with_progress(&c, &llm, &[n_a.clone(), n_b.clone()], &mat_opts, |_| {})
        .await
        .unwrap();
    assert_eq!(rep_ab.nodes_materialized, 2);
    assert_eq!(rep_ab.nodes_failed, 0);
    assert!(rep_ab.extracted_nodes_created >= 4);
    assert!(rep_ab.edges_confirmed >= 2);

    // Capture confirmed edges in `knowledge` before deepening C
    let before_edges = c
        .store()
        .resolved_edges("mat_test", &[EdgeStatus::Confirmed], None)
        .await
        .unwrap();
    let ab_applies: Vec<String> = before_edges
        .iter()
        .filter(|e| e.rel_label == "applies_to")
        .map(|e| e.id.clone())
        .collect();
    assert_eq!(ab_applies.len(), 2);

    // 2. Surgically materialize ONLY deferred node [C] on demand
    let rep_c = materialize_nodes_with_progress(&c, &llm, std::slice::from_ref(&n_c), &mat_opts, |_| {})
        .await
        .unwrap();
    assert_eq!(rep_c.nodes_materialized, 1);
    assert_eq!(rep_c.nodes_failed, 0);

    // Verify A and B edges were NOT superseded!
    let after_edges = c
        .store()
        .resolved_edges("mat_test", &[EdgeStatus::Confirmed], None)
        .await
        .unwrap();
    for id in &ab_applies {
        assert!(
            after_edges.iter().any(|e| &e.id == id),
            "existing materialized edge {id} from A/B must remain intact when deepening C"
        );
    }
    // Verify `derived_from` provenance edge pointing back to base node C
    assert!(
        after_edges
            .iter()
            .any(|e| e.rel_label == "derived_from" && e.dst == n_c && e.layer == "knowledge"),
        "expected Confirmed derived_from provenance edge pointing back to base node C"
    );

    // Verify C was promoted on demand and stamped in props
    let stored_c = c.store().get_node("mat_test", &n_c).await.unwrap().unwrap();
    let cp = stored_c.props.as_ref().unwrap();
    assert_eq!(cp["materialization_state"], "materialized");
    assert_eq!(cp["triage_tier"], "eager");
    assert_eq!(cp["triage_source"], "on_demand");
    assert_eq!(cp["materialized_layer"], "knowledge");
    assert!(cp["materialized_by_layer"]["knowledge"]["hash"].is_string());

    // 3. Re-running materialize on [C] without text change => skipped (0 LLM calls!)
    let calls_before_skip = llm_calls.load(Ordering::SeqCst);
    let rep_skip = materialize_nodes_with_progress(&c, &llm, std::slice::from_ref(&n_c), &mat_opts, |_| {})
        .await
        .unwrap();
    assert_eq!(rep_skip.nodes_skipped_unchanged, 1);
    assert_eq!(rep_skip.nodes_materialized, 0);
    assert_eq!(llm_calls.load(Ordering::SeqCst), calls_before_skip);

    // 4. Uniformity with v0.3.0 structured ingest: mix 1 new text node + 1 CSV dataset node
    let csv = "Region;Year;Rate\nNorth;2025;88,5\nNorth;2026*;90,1\nSouth;2025;79,0\nSouth;2026*;81,2\n\"Source: National Stats\"\n";
    let srep = ingest_structured(
        &c,
        csv,
        StructuredFormat::Csv,
        &StructuredIngestOpts {
            source_uri: "file:///rates.csv".into(),
            title: Some("Regional Rates".into()),
            eval_mode: StructuredEvalMode::None,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let n_d = c
        .add_node(Node::new("article", "Article D", "Article C applies to Target C."))
        .await
        .unwrap();

    let rep_mix = materialize_nodes_with_progress(
        &c,
        &llm,
        &[n_d.clone(), srep.root_node_id.clone()],
        &mat_opts,
        |_| {},
    )
    .await
    .unwrap();
    assert_eq!(rep_mix.nodes_materialized, 2);
    assert_eq!(rep_mix.nodes_failed, 0);
    let ds_after = c
        .store()
        .get_node("mat_test", &srep.root_node_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        ds_after.props.as_ref().unwrap()["materialization_state"],
        "materialized"
    );
}
