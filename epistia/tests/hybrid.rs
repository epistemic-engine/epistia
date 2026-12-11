//! Phase 2: hybrid recall through the facade with a deterministic offline
//! embedder (D18: no network in tests). The real Ollama path is exercised
//! by the ignored live test in `live_ollama.rs`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use epistia::{Epistia, Embedder, Error, HitSource, Node, NodeUpdate, RecallOpts, Result};

/// Deterministic keyword-count embedder, dim 4: [mimir, database, wiki, hosting].
struct KeywordEmbedder;

const KEYWORDS: [&str; 4] = ["mimir", "database", "wiki", "hosting"];

fn kw_vec(text: &str) -> Vec<f32> {
    let lower = text.to_lowercase();
    let mut v: Vec<f32> = KEYWORDS.iter().map(|k| lower.matches(k).count() as f32).collect();
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in &mut v {
            *x /= norm;
        }
    }
    v
}

#[async_trait]
impl Embedder for KeywordEmbedder {
    fn model(&self) -> &str {
        "keyword-test"
    }
    fn dim(&self) -> usize {
        4
    }
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| kw_vec(t)).collect())
    }
}

/// Counts embed calls and batch sizes (D32 assertions).
struct CountingEmbedder {
    calls: Arc<AtomicUsize>,
    texts: Arc<AtomicUsize>,
}

#[async_trait]
impl Embedder for CountingEmbedder {
    fn model(&self) -> &str {
        "counting-test"
    }
    fn dim(&self) -> usize {
        4
    }
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.texts.fetch_add(texts.len(), Ordering::SeqCst);
        Ok(texts.iter().map(|t| kw_vec(t)).collect())
    }
}

async fn setup() -> Epistia {
    Epistia::builder()
        .sqlite(":memory:")
        .namespace("a")
        .embedder(KeywordEmbedder)
        .build()
        .await
        .unwrap()
}

#[tokio::test]
async fn hybrid_fuses_both_arms_with_exact_rrf() {
    let c = setup().await;
    let n1 = c.add_node(Node::new("entity", "Mimir", "database server")).await.unwrap();
    let n2 = c.add_node(Node::new("entity", "Saga", "wiki server")).await.unwrap();
    // foreign namespace: same label, must never surface
    c.store().add_node("b", Node::new("entity", "Mimir other", "database")).await.unwrap();

    let hits = c.recall("mimir", RecallOpts::hybrid(10)).await.unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].id, n1);
    assert_eq!(hits[0].via, HitSource::Both);
    assert!((hits[0].rrf - 2.0 / 61.0).abs() < 1e-6);
    // n2 matches only the vector arm (k=100 admits it), never the text arm
    assert_eq!(hits[1].id, n2);
    assert_eq!(hits[1].via, HitSource::Semantic);
    assert!((hits[1].rrf - 1.0 / 62.0).abs() < 1e-6);
    assert!(hits.iter().all(|h| h.p_relevant.is_none())); // D38: judge-only
}

#[tokio::test]
async fn semantic_only_skips_fts() {
    let c = setup().await;
    let n2 = c.add_node(Node::new("entity", "Saga", "wiki server")).await.unwrap();
    c.add_node(Node::new("entity", "Mimir", "database server")).await.unwrap();
    let hits = c.recall("wiki", RecallOpts::semantic_only(10)).await.unwrap();
    assert_eq!(hits[0].id, n2);
    assert!(hits.iter().all(|h| h.via == HitSource::Semantic));
    assert!((hits[0].rrf - 1.0 / 61.0).abs() < 1e-6);
}

#[tokio::test]
async fn text_only_pays_no_embed_call() {
    let calls = Arc::new(AtomicUsize::new(0));
    let c = Epistia::builder()
        .sqlite(":memory:")
        .embedder(CountingEmbedder { calls: calls.clone(), texts: Arc::new(AtomicUsize::new(0)) })
        .build()
        .await
        .unwrap();
    c.add_node(Node::new("entity", "Mimir", "database")).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1); // add_node embedded once
    let hits = c.recall("mimir", RecallOpts::text_only(10)).await.unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(calls.load(Ordering::SeqCst), 1); // recall embedded nothing
}

#[tokio::test]
async fn add_nodes_embeds_in_one_batch() {
    let calls = Arc::new(AtomicUsize::new(0));
    let texts = Arc::new(AtomicUsize::new(0));
    let c = Epistia::builder()
        .sqlite(":memory:")
        .embedder(CountingEmbedder { calls: calls.clone(), texts: texts.clone() })
        .build()
        .await
        .unwrap();
    let ids = c
        .add_nodes(vec![
            Node::new("entity", "Mimir", "database server"),
            Node::new("entity", "Saga", "wiki server"),
            Node::new("relation", "runs on", "hosting relation"),
        ])
        .await
        .unwrap();
    assert_eq!(ids.len(), 3);
    assert_eq!(calls.load(Ordering::SeqCst), 1); // D32: one batched call
    assert_eq!(texts.load(Ordering::SeqCst), 3);
    // vectors are really there: semantic recall finds the wiki node
    let hits = c.recall("wiki", RecallOpts::semantic_only(1)).await.unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].label, "Saga");
}

#[tokio::test]
async fn update_node_reembeds() {
    let c = setup().await;
    let id = c.add_node(Node::new("entity", "Mimir", "database server")).await.unwrap();
    c.update_node(&id, NodeUpdate { body: Some("wiki server".into()), ..Default::default() })
        .await
        .unwrap();
    // FTS moved immediately…
    assert!(c.recall("database", RecallOpts::text_only(10)).await.unwrap().is_empty());
    // …and the vector arm followed (staleness rule, v0.11)
    let hits = c.recall("wiki", RecallOpts::semantic_only(1)).await.unwrap();
    assert_eq!(hits[0].id, id);
    // unknown node errors
    assert!(c.update_node("nope", NodeUpdate { label: Some("x".into()), ..Default::default() }).await.is_err());
}

#[tokio::test]
async fn embedder_meta_guard_through_builder() {
    // first build fixes model+dim; a different embedder on the same file errors
    let dir = std::env::temp_dir().join(format!("epistia-hybrid-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.db");
    {
        let _c = Epistia::builder().sqlite(&path).embedder(KeywordEmbedder).build().await.unwrap();
    }
    struct OtherEmbedder;
    #[async_trait]
    impl Embedder for OtherEmbedder {
        fn model(&self) -> &str {
            "other-model"
        }
        fn dim(&self) -> usize {
            4
        }
        async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| vec![0.0; 4]).collect())
        }
    }
    let res = Epistia::builder().sqlite(&path).embedder(OtherEmbedder).build().await;
    assert!(matches!(res, Err(Error::EmbedderMismatch { .. })));
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn default_recall_excludes_metanodes_and_strips_stopwords() {
    let c = setup().await;
    let entity = c.add_node(Node::new("entity", "Mimir", "relational database server")).await.unwrap();
    let rel = c.add_node(Node::new("relation", "runs on", "The subject is hosted on the database")).await.unwrap();
    let lbl = c.add_node(Node::new("label", "database", "database infrastructure tag")).await.unwrap();

    // Natural-language query with stopwords: entity wins, relation/label excluded by default
    for opts in [RecallOpts::text_only(10), RecallOpts::hybrid(10), RecallOpts::semantic_only(10)] {
        let hits = c.recall("where is the relational database", opts).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, entity);
    }

    // Explicit kind filters still search relations and labels
    let rel_hits = c.recall("database", RecallOpts::hybrid(10).kind("relation")).await.unwrap();
    assert_eq!(rel_hits.len(), 1);
    assert_eq!(rel_hits[0].id, rel);

    let lbl_hits = c.recall("database", RecallOpts::hybrid(10).kind("label")).await.unwrap();
    assert_eq!(lbl_hits.len(), 1);
    assert_eq!(lbl_hits[0].id, lbl);
}

struct ToggleFailEmbedder {
    fail: Arc<AtomicBool>,
}

#[async_trait]
impl Embedder for ToggleFailEmbedder {
    fn model(&self) -> &str {
        "toggle-fail-test"
    }
    fn dim(&self) -> usize {
        4
    }
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if self.fail.load(Ordering::SeqCst) {
            return Err(Error::Embed("simulated embedder outage".into()));
        }
        Ok(texts.iter().map(|t| kw_vec(t)).collect())
    }
}

fn node_and_vec_counts(raw: &epistia::SqliteStore) -> (i64, i64) {
    let conn = raw.conn();
    let nodes: i64 = conn.query_row("SELECT count(*) FROM node", [], |r| r.get(0)).unwrap();
    let vecs: i64 = conn.query_row("SELECT count(*) FROM node_vec", [], |r| r.get(0)).unwrap();
    (nodes, vecs)
}

#[tokio::test]
async fn failed_embed_writes_no_orphan_nodes() {
    let fail = Arc::new(AtomicBool::new(true));
    let raw = epistia::SqliteStore::open_in_memory().unwrap();
    let c = Epistia::builder()
        .store(Arc::new(raw.clone()))
        .namespace("a")
        .embedder(ToggleFailEmbedder { fail: fail.clone() })
        .build()
        .await
        .unwrap();

    assert!(c.add_node(Node::new("entity", "Mimir", "database server")).await.is_err());
    assert_eq!(node_and_vec_counts(&raw), (0, 0));

    assert!(c
        .add_nodes(vec![
            Node::new("entity", "Mimir", "database server"),
            Node::new("entity", "Saga", "wiki server"),
        ])
        .await
        .is_err());
    assert_eq!(node_and_vec_counts(&raw), (0, 0));

    // Once the embedder recovers, the same batch lands completely with matching vectors.
    fail.store(false, Ordering::SeqCst);
    let ids = c
        .add_nodes(vec![
            Node::new("entity", "Mimir", "database server"),
            Node::new("entity", "Saga", "wiki server"),
        ])
        .await
        .unwrap();
    assert_eq!(ids.len(), 2);
    assert_eq!(node_and_vec_counts(&raw), (2, 2));
}

#[tokio::test]
async fn failed_embed_on_update_leaves_node_and_vector_untouched() {
    let fail = Arc::new(AtomicBool::new(false));
    let raw = epistia::SqliteStore::open_in_memory().unwrap();
    let c = Epistia::builder()
        .store(Arc::new(raw.clone()))
        .namespace("a")
        .embedder(ToggleFailEmbedder { fail: fail.clone() })
        .build()
        .await
        .unwrap();

    let id = c.add_node(Node::new("entity", "Mimir", "database server")).await.unwrap();
    assert_eq!(node_and_vec_counts(&raw), (1, 1));

    fail.store(true, Ordering::SeqCst);
    assert!(c
        .update_node(&id, NodeUpdate { body: Some("wiki server".into()), ..Default::default() })
        .await
        .is_err());

    let stored = c.store().get_node("a", &id).await.unwrap().unwrap();
    assert_eq!(stored.body, "database server");
    assert_eq!(c.recall("database", RecallOpts::text_only(10)).await.unwrap().len(), 1);
    assert!(c.recall("wiki", RecallOpts::text_only(10)).await.unwrap().is_empty());
    assert_eq!(node_and_vec_counts(&raw), (1, 1));
}

#[tokio::test]
async fn add_nodes_rolls_back_entire_batch_on_constraint_failure() {
    let raw = epistia::SqliteStore::open_in_memory().unwrap();
    let c = Epistia::builder()
        .store(Arc::new(raw.clone()))
        .namespace("a")
        .embedder(KeywordEmbedder)
        .build()
        .await
        .unwrap();
    let res = c
        .add_nodes(vec![
            Node::new("entity", "Mimir", "database server").slug("dup"),
            Node::new("entity", "Saga", "wiki server").slug("dup"),
        ])
        .await;
    assert!(res.is_err());
    assert_eq!(node_and_vec_counts(&raw), (0, 0));
}

#[tokio::test]
async fn short_embed_response_writes_no_nodes() {
    struct ShortEmbedder;
    #[async_trait]
    impl Embedder for ShortEmbedder {
        fn model(&self) -> &str {
            "short-test"
        }
        fn dim(&self) -> usize {
            4
        }
        async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().take(1).map(|t| kw_vec(t)).collect())
        }
    }

    let raw = epistia::SqliteStore::open_in_memory().unwrap();
    let c = Epistia::builder()
        .store(Arc::new(raw.clone()))
        .namespace("a")
        .embedder(ShortEmbedder)
        .build()
        .await
        .unwrap();

    let err = c
        .add_nodes(vec![
            Node::new("entity", "Mimir", "database server"),
            Node::new("entity", "Saga", "wiki server"),
        ])
        .await
        .unwrap_err();
    assert!(matches!(err, Error::Embed(_)));
    assert_eq!(node_and_vec_counts(&raw), (0, 0));
}
