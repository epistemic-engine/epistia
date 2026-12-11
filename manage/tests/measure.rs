//! P3: measure produces evidence + go/no-go; degraded (no tags assigned) →
//! scoped == full → neutral recommendation (measure-first gate).

use epistia::{Epistia, Node};

#[tokio::test]
async fn measure_degraded_neutral_and_evidence_fields() {
    let dir = std::env::temp_dir().join(format!("epistia-measure-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let db = dir.join("t.db");
    {
        let c = Epistia::builder().sqlite(&db).namespace("t").build().await.unwrap();
        c.add_node(Node::new("entity", "Mimir", "PostgreSQL database server").id("mimir")).await.unwrap();
        c.add_node(Node::new("relation", "provides", "subject offers service").id("r1")).await.unwrap();
        c.add_edge(epistia::Edge { status: epistia::EdgeStatus::Confirmed, ..epistia::Edge::proposed("mimir", "r1", "mimir") }).await.unwrap();
    }
    epistia_manage::tags::induce_label(&db, "infrastructure", "network infrastructure", false).await.unwrap();
    // no judge → assign 0 → no tag members → scoped == full
    let ev = epistia_manage::measure::measure(&db, &epistia_manage::measure::default_queries()).await.unwrap();
    assert_eq!(ev.recall_at_1_full, ev.recall_at_1_scoped);
    assert_eq!(ev.mrr_full, ev.mrr_scoped);
    assert!(ev.recommendation.contains("NO-GO") || ev.recommendation.contains("neutral"));
    assert!(!ev.q5_scale.is_empty());
    assert!(ev.node_count >= 2);
    std::fs::remove_dir_all(&dir).ok();
}
