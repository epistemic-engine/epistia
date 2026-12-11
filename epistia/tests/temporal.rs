//! Integration tests for bi-temporal edge validity (`valid_from` / `valid_until`,
//! `as_of` point-in-time queries, `supersede_edge` auto-closing, and non-overlapping
//! P4 contradiction skip) — TODO #3.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use epistia::judge::{
    Answer, AnswerValue, Gate, Judge, JudgeCaps, Judgement, QType, Questions, ReasonOpts,
};
use epistia::{Epistia, Edge, EdgeStatus, ExpandOpts, Node, PprOpts};
use serde_json::Value;

struct CountingJudge {
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl Judge for CountingJudge {
    fn model(&self) -> &str {
        "counting-mock"
    }
    async fn caps(&self) -> epistia::Result<JudgeCaps> {
        Ok(JudgeCaps {
            max_choice: 255,
            min_choice: 1,
            max_score: 255,
            min_score: 1,
            max_state_bytes: 32_768,
            max_batch: 20,
            max_questions: 32,
        })
    }
    async fn ask(
        &self,
        _state: &Value,
        questions: &Questions,
        _opts: &ReasonOpts,
    ) -> epistia::Result<Judgement> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut answers = BTreeMap::new();
        let mut probs = BTreeMap::new();
        probs.insert("true".into(), 0.95);
        probs.insert("false".into(), 0.05);
        for (id, _) in questions.iter() {
            answers.insert(
                id.clone(),
                Answer {
                    qtype: QType::Noul,
                    value: AnswerValue::Bool(true),
                    probability: 0.95,
                    confidence: 0.95,
                    margin: 0.45,
                    gate: Gate::Accepted,
                    probabilities: probs.clone(),
                    legend: None,
                },
            );
        }
        Ok(Judgement {
            answers,
            state_sha256: "mock".into(),
            model: self.model().into(),
            raw_request: "{}".into(),
            raw_response: "{}".into(),
            decision_id: None,
            duration_ms: 1,
            usage: Default::default(),
            retried: false,
        })
    }
}

#[tokio::test]
async fn bitemporal_expand_ppr_sql_supersede_and_p4_skip() {
    let calls = Arc::new(AtomicUsize::new(0));
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("homelab")
        .judge(CountingJudge { calls: calls.clone() })
        .build()
        .await
        .unwrap();

    let pg = c.add_node(Node::new("topic", "PostgreSQL", "Primary DB")).await.unwrap();
    let oldbox = c.add_node(Node::new("topic", "OldBox", "Legacy server")).await.unwrap();
    let mimir = c.add_node(Node::new("topic", "Mimir", "Current server")).await.unwrap();
    let future = c.add_node(Node::new("topic", "NewCluster", "Planned 2030 cluster")).await.unwrap();
    let rejected_box = c.add_node(Node::new("topic", "WrongBox", "Rejected claim")).await.unwrap();
    let rel = c.relation("runs_on", "Service is hosted on server").await.unwrap();

    // E1: historical (2024-01-01 .. open -> will be auto-closed when superseded by E2 starting 2025-06-01!)
    let e1 = c
        .add_edge(
            Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&pg, &rel, &oldbox) }
                .valid_from("2024-01-01"),
        )
        .await
        .unwrap();

    // E2: current (2025-06-01 .. open)
    let e2 = c
        .add_edge(
            Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&pg, &rel, &mimir) }
                .valid_from("2025-06-01"),
        )
        .await
        .unwrap();

    // Supersede E1 with E2 -> must automatically set E1.valid_until = E2.valid_from ("2025-06-01T00:00:00.000Z")!
    c.supersede_edge(&e1, &e2, Some("Migrated PostgreSQL to Mimir")).await.unwrap();
    let e1_row = c.store().get_edge("homelab", &e1).await.unwrap().unwrap();
    assert_eq!(e1_row.status, "superseded");
    assert_eq!(e1_row.valid_until.as_deref(), Some("2025-06-01T00:00:00.000Z"));

    // E3: planned future migration (2030-01-01 .. open)
    let _e3 = c
        .add_edge(
            Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&pg, &rel, &future) }
                .valid_from("2030-01-01"),
        )
        .await
        .unwrap();

    // E4: rejected edge covering 2024..2026 -> must NEVER reappear even under `as_of`!
    let _e4 = c
        .add_edge(
            Edge { status: EdgeStatus::Rejected, ..Edge::proposed(&pg, &rel, &rejected_box) }
                .valid_from("2024-01-01")
                .valid_until("2026-01-01"),
        )
        .await
        .unwrap();

    // Validation: valid_from >= valid_until must error
    assert!(c
        .add_edge(Edge::proposed(&pg, &rel, &mimir).valid_from("2026-01-01").valid_until("2025-01-01"))
        .await
        .is_err());

    // 1. Default `expand` ("now", 2026): sees ONLY Mimir (not OldBox, not 2030 NewCluster, not WrongBox)!
    let sub_now = c.expand(ExpandOpts::from(std::slice::from_ref(&pg)).hops(1)).await.unwrap();
    let now_ids: Vec<&str> = sub_now.nodes.iter().map(|n| n.id.as_str()).collect();
    assert!(now_ids.contains(&mimir.as_str()));
    assert!(!now_ids.contains(&oldbox.as_str()));
    assert!(!now_ids.contains(&future.as_str()));
    assert!(!now_ids.contains(&rejected_box.as_str()));

    // 2. Time-travel `as_of("2025-03-01")`: sees ONLY OldBox (superseded later, NOT Mimir, NOT WrongBox)!
    let sub_past = c
        .expand(ExpandOpts::from(std::slice::from_ref(&pg)).hops(1).as_of("2025-03-01"))
        .await
        .unwrap();
    let past_ids: Vec<&str> = sub_past.nodes.iter().map(|n| n.id.as_str()).collect();
    assert!(past_ids.contains(&oldbox.as_str()));
    assert!(!past_ids.contains(&mimir.as_str()));
    assert!(!past_ids.contains(&future.as_str()));
    assert!(!past_ids.contains(&rejected_box.as_str()));

    // 3. Future point-in-time `as_of("2030-06-01")`: sees BOTH Mimir (still open) AND NewCluster!
    let sub_fut = c
        .expand(ExpandOpts::from(std::slice::from_ref(&pg)).hops(1).as_of("2030-06-01"))
        .await
        .unwrap();
    let fut_ids: Vec<&str> = sub_fut.nodes.iter().map(|n| n.id.as_str()).collect();
    assert!(fut_ids.contains(&mimir.as_str()));
    assert!(fut_ids.contains(&future.as_str()));
    assert!(!fut_ids.contains(&oldbox.as_str()));

    // 4. PPR respects `as_of` too
    let ppr_past = c.ppr(PprOpts::from(std::slice::from_ref(&pg)).as_of("2025-03-01")).await.unwrap();
    assert!(ppr_past.hits.iter().any(|h| h.id == oldbox));
    assert!(!ppr_past.hits.iter().any(|h| h.id == mimir));

    // 5. Symbolic SQL checks respect `as_of`
    let cnt_now = c.relation_counts(Some("runs_on")).await.unwrap();
    assert_eq!(cnt_now[0].edge_count, 1); // Only E2 (Mimir) is active at `now`
    let cnt_past = c.relation_counts_as_of(Some("runs_on"), Some("2025-03-01")).await.unwrap();
    assert_eq!(cnt_past[0].edge_count, 1); // Only E1 (OldBox) was active in March 2025
    let cnt_fut = c.relation_counts_as_of(Some("runs_on"), Some("2030-06-01")).await.unwrap();
    assert_eq!(cnt_fut[0].edge_count, 2); // E2 + E3 active in 2030

    // 6. P4 non-overlapping contradiction skip: E1 [2024-01-01, 2025-06-01) vs E2 [2025-06-01, ∞)
    //    must return Bool(false) with ZERO judge calls and ZERO contradiction rows!
    let before = calls.load(Ordering::SeqCst);
    let (ans, row) = c.contradict(&e1, &e2, ReasonOpts::default()).await.unwrap();
    assert_eq!(ans.value, AnswerValue::Bool(false));
    assert!(row.is_none());
    assert_eq!(calls.load(Ordering::SeqCst), before, "non-overlapping edges must skip P4 judge call");

    // Overlapping pair (E2 [2025-06-01, ∞) vs E3 [2030-01-01, ∞)) DOES invoke P4 judge!
    let (ans2, row2) = c.contradict(&e2, &_e3, ReasonOpts::default()).await.unwrap();
    assert_eq!(ans2.value, AnswerValue::Bool(true));
    assert!(row2.is_some());
    assert_eq!(calls.load(Ordering::SeqCst), before + 1);
}
