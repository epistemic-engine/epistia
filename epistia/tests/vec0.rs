//! Phase 1 step 4: the schema and the §7 hybrid query against the **real**
//! vec0 extension (the Python harness could only stub it). Closes the
//! "still unverified against real vec0" item in Epistia - Status §6.

use std::sync::Arc;

use epistia::{Epistia, Error, Node, RecallOpts, SqliteStore};

/// Verbatim from `Epistia Core.md` §7 (v0.12, namespace-prefiltered text arm).
const HYBRID: &str = include_str!("hybrid.sql");

async fn setup() -> (Epistia, SqliteStore) {
    let raw = SqliteStore::open_in_memory().unwrap();
    let c = Epistia::builder()
        .store(Arc::new(raw.clone()))
        .namespace("a")
        .build()
        .await
        .unwrap();
    c.store().set_embedder("test-embedder", 4).await.unwrap();
    (c, raw)
}

fn add_vector(raw: &SqliteStore, id: &str, vec: &str) {
    let conn = raw.conn();
    conn.execute(
        "INSERT INTO node_vec(rowid, embedding, namespace, kind)
         SELECT rowid, ?2, namespace, kind FROM node WHERE id = ?1",
        rusqlite::params![id, vec],
    )
    .unwrap();
}

#[tokio::test]
async fn vec0_extension_registered_and_lazy_table_created() {
    let (c, raw) = setup().await;
    {
        let conn = raw.conn();
        let version: String = conn.query_row("SELECT vec_version()", [], |r| r.get(0)).unwrap();
        assert!(version.starts_with('v'), "vec_version: {version}");
        // Real vec0 adds 6 shadow tables + sqlite_sequence (22 sqlite_master
        // entries total); the spec's "15 tables" was the vec0-stubbed count.
        // Assert on the declared objects instead — stable across extensions.
        let declared: i64 = conn
            .query_row(
                "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name IN
                 ('meta','source','node','node_fts','node_vec','edge','mention','decision',
                  'relation_alias','relation_inverse','contradiction')",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(declared, 11);
        let views: i64 = conn.query_row("SELECT count(*) FROM sqlite_master WHERE type = 'view'", [], |r| r.get(0)).unwrap();
        let triggers: i64 = conn.query_row("SELECT count(*) FROM sqlite_master WHERE type = 'trigger'", [], |r| r.get(0)).unwrap();
        assert_eq!((views, triggers), (3, 11));
    }
    assert!(c.store().node_vec_exists().await);
    // dimension fixed at creation: a different dim must error (D17)
    assert!(matches!(c.store().set_embedder("test-embedder", 8).await, Err(Error::EmbedderMismatch { .. })));
}

#[tokio::test]
async fn knn_with_namespace_partition_key() {
    let (c, raw) = setup().await;
    let n1 = c.add_node(Node::new("entity", "Mimir", "database server")).await.unwrap();
    let n3 = c.store().add_node("b", Node::new("entity", "Mimir other", "database")).await.unwrap();
    add_vector(&raw, &n1, "[1.0, 0.0, 0.0, 0.0]");
    add_vector(&raw, &n3, "[1.0, 0.0, 0.0, 0.0]");

    let conn = raw.conn();
    let rows: Vec<i64> = conn
        .prepare("SELECT rowid FROM node_vec WHERE embedding MATCH ?1 AND k = 10 AND namespace = 'a'")
        .unwrap()
        .query_map(["[1.0, 0.0, 0.0, 0.0]"], |r| r.get(0))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    let rowid1: i64 = conn.query_row("SELECT rowid FROM node WHERE id = ?1", [&n1], |r| r.get(0)).unwrap();
    assert_eq!(rows, vec![rowid1]); // namespace b never leaks through the partition key
}

#[tokio::test]
async fn hybrid_query_rrf_exact_and_isolated() {
    let (c, raw) = setup().await;
    let n1 = c.add_node(Node::new("entity", "Mimir", "database server")).await.unwrap();
    let n2 = c.add_node(Node::new("entity", "Mimir postgres", "relational database")).await.unwrap();
    let n3 = c.store().add_node("b", Node::new("entity", "Mimir other", "database")).await.unwrap();
    add_vector(&raw, &n1, "[1.0, 0.0, 0.0, 0.0]");
    add_vector(&raw, &n2, "[0.9, 0.1, 0.0, 0.0]");
    add_vector(&raw, &n3, "[1.0, 0.0, 0.0, 0.0]");

    let conn = raw.conn();
    let rows: Vec<(String, f64)> = conn
        .prepare(HYBRID)
        .unwrap()
        .query_map(rusqlite::params!["mimir", "[1.0, 0.0, 0.0, 0.0]", "a", 10, None::<String>], |r| {
            Ok((r.get(0)?, r.get(3)?))
        })
        .unwrap()
        .map(|r| r.unwrap())
        .collect();

    assert_eq!(rows.iter().map(|r| r.0.as_str()).collect::<Vec<_>>(), vec![n1.as_str(), n2.as_str()]);
    assert!((rows[0].1 - 2.0 / 61.0).abs() < 1e-9, "rank1 both arms: {}", rows[0].1);
    assert!((rows[1].1 - 2.0 / 62.0).abs() < 1e-9, "rank2 both arms: {}", rows[1].1);
    assert!(!rows.iter().any(|r| r.0 == n3));
}

#[tokio::test]
async fn hybrid_kind_filter_searches_the_vocabulary() {
    let (c, raw) = setup().await;
    let e = c.add_node(Node::new("entity", "Mimir", "database")).await.unwrap();
    let r = c.add_node(Node::new("relation", "runs on", "mimir hosting relation")).await.unwrap();
    add_vector(&raw, &e, "[1.0, 0.0, 0.0, 0.0]");
    add_vector(&raw, &r, "[1.0, 0.0, 0.0, 0.0]");

    let conn = raw.conn();
    let ids: Vec<String> = conn
        .prepare(HYBRID)
        .unwrap()
        .query_map(rusqlite::params!["mimir", "[1.0, 0.0, 0.0, 0.0]", "a", 10, Some("relation")], |r| r.get(0))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    assert_eq!(ids, vec![r]); // ?5 = 'relation' → P5 funnel path
}

#[tokio::test]
async fn delete_node_cleans_vec0_when_present() {
    let (c, raw) = setup().await;
    let n1 = c.add_node(Node::new("entity", "Mimir", "database")).await.unwrap();
    add_vector(&raw, &n1, "[1.0, 0.0, 0.0, 0.0]");
    c.delete_node(&n1).await.unwrap();
    {
        let conn = raw.conn();
        let left: i64 = conn.query_row("SELECT count(*) FROM node_vec", [], |r| r.get(0)).unwrap();
        assert_eq!(left, 0);
    }
    // text recall also empty
    assert!(c.recall("mimir", RecallOpts::text_only(10)).await.unwrap().is_empty());
}
