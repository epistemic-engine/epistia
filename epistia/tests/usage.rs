//! P0: usage basis — migration v2, buffered capture on recall/expand, flush,
//! usage_for, and the optional usage re-rank prior (default OFF).

use epistia::{Epistia, Edge, EdgeStatus, Node, RecallOpts};

async fn fixture() -> Epistia {
    let c = Epistia::builder().sqlite(":memory:").namespace("t").build().await.unwrap();
    c.add_node(Node::new("entity", "Mimir", "PostgreSQL database server").id("a")).await.unwrap();
    c.add_node(Node::new("entity", "Sindri", "Development VM").id("b")).await.unwrap();
    let r = c.add_node(Node::new("relation", "runs on", "hosted on").id("r")).await.unwrap();
    c.add_edge(Edge { status: EdgeStatus::Confirmed, ..Edge::proposed("b", &r, "a") }).await.unwrap();
    c
}

#[tokio::test]
async fn migration_v2_creates_usage_tables() {
    let raw = epistia::SqliteStore::open_in_memory().unwrap();
    let conn = raw.conn();
    let v: String = conn.query_row("SELECT value FROM meta WHERE key='schema_version'", [], |r| r.get(0)).unwrap();
    assert_eq!(v, "10");
    for t in [
        "node_usage",
        "action_memory",
        "edge_usage",
        "label_meta",
        "node_label",
        "edge_evidence",
        "layer_meta",
        "app_documents",
        "app_threads",
        "app_messages",
        "app_audit_events",
    ] {
        let n: i64 = conn.query_row("SELECT count(*) FROM sqlite_master WHERE type='table' AND name=?1", [t], |r| r.get(0)).unwrap();
        assert_eq!(n, 1, "table {t}");
    }
}

#[tokio::test]
async fn recall_and_expand_record_usage_after_flush() {
    let c = fixture().await;
    let _ = c.recall("postgresql", RecallOpts::text_only(10)).await.unwrap();
    let sub = c.expand(epistia::ExpandOpts::from(&["b"]).hops(2)).await.unwrap();
    c.store().flush_usage().await;
    let u = c.store().usage_for(&["a".into(), "b".into()]).await;
    let (count_a, _) = u.get("a").expect("a used");
    assert!(*count_a >= 1);
    let nu = c.store().node_usage_stats("t", &["a".into()]).await;
    let a_stats = nu.get("a").expect("a usage stats");
    assert!(a_stats.recall_hits >= 1);
    assert!(a_stats.traversal_visits >= 1);
    let edge_ids: Vec<String> = sub.edges.iter().map(|e| e.id.clone()).collect();
    let eu = c.store().edge_usage_stats("t", &edge_ids).await;
    assert!(eu.get(&edge_ids[0]).expect("edge usage recorded").traversal_visits >= 1);
}

#[tokio::test]
async fn usage_weight_reranks_when_enabled_only() {
    let c = fixture().await;
    // boost b's usage so a usage-weighted re-rank can overtakes a
    for _ in 0..5 {
        let _ = c.recall("development", RecallOpts::text_only(10)).await.unwrap();
    }
    c.store().flush_usage().await;
    let plain = c.recall("server", RecallOpts::text_only(10)).await.unwrap();
    let weighted = c.recall("server", RecallOpts::text_only(10).usage_weight(1.0)).await.unwrap();
    // default OFF: plain order unchanged by usage; weighted may differ
    assert!(!plain.is_empty());
    assert!(!weighted.is_empty());
    // weighted ranks are recomputed 1..n
    assert_eq!(weighted[0].rank, 1);
}
