//! Tests for judge-gated cross-document entity deduplication and deterministic self-loop blocking.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use epistia::{
    Answer, AnswerValue, Epistia, Gate, Judge, JudgeCaps, Judgement, QType, Questions, ReasonOpts,
};
use epistia_ingest::{
    ingest_document, remember_structured, IngestOpts, Llm, RememberEdgeInput, RememberNodeInput,
    RememberStructuredOpts,
};
use serde_json::{json, Value};

struct MockCrossDocJudge {
    calls: Arc<AtomicUsize>,
    /// Approve merges whose incoming label matches any of these substrings (case-insensitive).
    approve_labels: Vec<String>,
}

#[async_trait]
impl Judge for MockCrossDocJudge {
    fn model(&self) -> &str {
        "mock-cross-doc-judge"
    }
    async fn caps(&self) -> epistia::Result<JudgeCaps> {
        Ok(JudgeCaps {
            max_choice: 32,
            min_choice: 2,
            max_score: 10,
            min_score: 1,
            max_state_bytes: 32_000,
            max_batch: 16,
            max_questions: 12,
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
        if let Some(map) = q_json.as_object() {
            for (qid, qdef) in map {
                let prompt = qdef["instructions"].as_str().unwrap_or("").to_lowercase();
                let approve = self
                    .approve_labels
                    .iter()
                    .any(|lbl| prompt.contains(&lbl.to_lowercase()));
                let (val, p_true) = if approve {
                    (AnswerValue::Bool(true), 0.95)
                } else {
                    (AnswerValue::Bool(false), 0.05)
                };
                let prob = if approve { p_true } else { 1.0 - p_true };
                let mut probs = BTreeMap::new();
                probs.insert("true".into(), p_true);
                probs.insert("false".into(), 1.0 - p_true);
                answers.insert(
                    qid.clone(),
                    Answer {
                        qtype: QType::Noul,
                        value: val,
                        probability: prob,
                        probabilities: probs,
                        margin: 0.45,
                        gate: Gate::Accepted,
                        confidence: prob,
                        legend: None,
                    },
                );
            }
        }
        Ok(Judgement {
            model: self.model().into(),
            answers,
            usage: Default::default(),
            state_sha256: "mock-cross-doc-sha256".into(),
            raw_request: json!({"state": state, "questions": q_json}).to_string(),
            raw_response: "{}".into(),
            decision_id: None,
            duration_ms: 1,
            retried: false,
        })
    }
}

struct SequenceLlm {
    responses: std::sync::Mutex<std::collections::VecDeque<String>>,
}

impl SequenceLlm {
    fn new(items: Vec<String>) -> Self {
        Self {
            responses: std::sync::Mutex::new(items.into()),
        }
    }
}

#[async_trait]
impl Llm for SequenceLlm {
    fn model(&self) -> &str {
        "mock-seq-llm"
    }
    async fn complete(&self, _system: &str, _user: &str) -> Result<String, String> {
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| "SequenceLlm exhausted".to_string())
    }
}

#[tokio::test]
async fn cross_doc_dedup_judges_and_separates_doc_artifacts_while_bridging_real_entities() {
    let calls = Arc::new(AtomicUsize::new(0));
    let judge = MockCrossDocJudge {
        calls: calls.clone(),
        approve_labels: vec!["Neo4j".into()],
    };
    let db = Epistia::builder()
        .sqlite(":memory:")
        .namespace("dedup_test")
        .judge(judge)
        .build()
        .await
        .expect("open in-memory db");

    // Document 1: introduces `Bijlage 1`, `Neo4j`, and `AlphaSys` (plus a self-loop edge to verify blocking!)
    let doc1_json = json!({
        "nodes": [
            {"kind": "topic", "label": "Bijlage 1", "body": "Overzicht van de tarieven in Document 1."},
            {"kind": "topic", "label": "Neo4j", "body": "Graph database used for storing knowledge graphs."},
            {"kind": "topic", "label": "AlphaSys", "body": "System Alpha from Document 1."}
        ],
        "edges": [
            {"src": "AlphaSys", "rel_label": "uses", "rel_body": "System uses datastore.", "dst": "Neo4j", "quote": "AlphaSys uses Neo4j."},
            {"src": "AlphaSys", "rel_label": "uses", "rel_body": "Self loop noise.", "dst": "AlphaSys", "quote": "AlphaSys uses AlphaSys."}
        ]
    })
    .to_string();

    let llm1 = SequenceLlm::new(vec![doc1_json]);
    let opts = IngestOpts {
        verbose: false,
        max_unit_chars: 500,
        ..IngestOpts::default()
    };
    let rep1 = ingest_document(
        &db,
        &llm1,
        "file:///doc1.md",
        "Document 1",
        "# Document 1\n\nAlphaSys uses Neo4j. Zie Bijlage 1.\n",
        &opts,
    )
    .await
    .expect("ingest doc1");

    assert_eq!(rep1.nodes_created, 3);
    assert_eq!(rep1.edges_proposed, 1, "genuine edge created");
    assert_eq!(rep1.edges_self_loop_skipped, 1, "self-loop deterministically blocked");
    assert_eq!(calls.load(Ordering::SeqCst), 0, "first doc has no cross-doc candidates");

    // Document 2 (2 reading units!): both units mention `Bijlage 1` and `Neo4j`
    let doc2_unit1 = json!({
        "nodes": [
            {"kind": "topic", "label": "Bijlage 1", "body": "Meetresultaten van Document 2."},
            {"kind": "topic", "label": "Neo4j", "body": "Graph database backend in Document 2."},
            {"kind": "topic", "label": "BetaSys", "body": "System Beta from Document 2."}
        ],
        "edges": [
            {"src": "BetaSys", "rel_label": "uses", "rel_body": "System uses datastore.", "dst": "Neo4j", "quote": "BetaSys uses Neo4j."},
            {"src": "Bijlage 1", "rel_label": "describes", "rel_body": "Section describes subject.", "dst": "BetaSys", "quote": "Bijlage 1 beschrijft BetaSys."}
        ]
    })
    .to_string();
    let doc2_unit2 = json!({
        "nodes": [
            {"kind": "topic", "label": "Bijlage 1", "body": "Verdere toelichting in Bijlage 1 van Document 2."},
            {"kind": "topic", "label": "Neo4j", "body": "Graph database backend in Document 2."}
        ],
        "edges": []
    })
    .to_string();

    let pad = "Aanvullende achtergrondtekst voor sectie een. ".repeat(14);
    let doc2_md = format!(
        "# Document 2\n\n## Deel 1\nBetaSys uses Neo4j. Bijlage 1 beschrijft BetaSys. {pad}\n\n## Deel 2\nNogmaals Neo4j en Bijlage 1. {pad}\n"
    );
    let llm2 = SequenceLlm::new(vec![doc2_unit1, doc2_unit2]);
    let rep2 = ingest_document(&db, &llm2, "file:///doc2.md", "Document 2", &doc2_md, &opts)
        .await
        .expect("ingest doc2");

    assert_eq!(rep2.cross_doc_merges_approved, 1, "Neo4j approved as genuine cross-doc bridge");
    assert_eq!(rep2.cross_doc_merges_rejected, 1, "Bijlage 1 rejected as document-local artifact");
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "Unit 1 judges both candidates in 1 batched call; Unit 2 reuses doc cache with 0 extra judge calls"
    );

    // Verify graph state: 1 shared Neo4j node, 2 distinct `Bijlage 1` nodes!
    let all_nodes = db
        .query_nodes(&epistia::NodeFilter::default())
        .await
        .expect("list nodes");
    let neo_cnt = all_nodes.iter().filter(|n| n.label == "Neo4j").count();
    let bijlage_cnt = all_nodes.iter().filter(|n| n.label == "Bijlage 1").count();
    assert_eq!(neo_cnt, 1, "Neo4j merged across doc1 and doc2");
    assert_eq!(bijlage_cnt, 2, "Bijlage 1 stayed separate per document");
}

#[tokio::test]
async fn remember_structured_blocks_self_loop_edges_by_default() {
    let db = Epistia::builder()
        .sqlite(":memory:")
        .namespace("mem_loop")
        .build()
        .await
        .expect("open in-memory db");

    let nodes = vec![RememberNodeInput {
        kind: "topic".into(),
        label: "Text chunking".into(),
        body: "Splits documents into chunks.".into(),
        quote: None,
        layer: None,
        props: None,
    }];
    let edges = vec![RememberEdgeInput {
        src: "Text chunking".into(),
        rel_label: "generates".into(),
        rel_body: Some("Process generates artifact.".into()),
        dst: "Text chunking".into(),
        note: None,
        quote: None,
        valid_from: None,
        valid_until: None,
        layer: None,
        props: None,
    }];

    let rep = remember_structured(&db, &nodes, &edges, &RememberStructuredOpts::default())
        .await
        .expect("remember_structured");
    assert_eq!(rep.edges_proposed, 0);
    assert_eq!(rep.edges_self_loop_skipped, 1);
}
