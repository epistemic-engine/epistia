//! Live integration against the real Ollama server (192.0.2.29).
//! Ignored by default — run with:
//!   cargo test --test live_ollama -- --ignored --nocapture
//!
//! Also re-measures the D27 separation probe on real graph content
//! (the original probe was one query against two documents).

use epistia::{Epistia, Node, OllamaEmbedder, RecallOpts};

const BASE: &str = "http://127.0.0.1:11434";
const MODEL: &str = "qwen3-embedding:4b";

async fn live() -> Epistia {
    Epistia::builder()
        .sqlite(":memory:")
        .namespace("servers")
        .embedder(OllamaEmbedder::new(BASE, MODEL, 1024))
        .build()
        .await
        .unwrap()
}

#[tokio::test]
#[ignore = "needs the live Ollama server on 192.0.2.29"]
async fn hybrid_recall_over_real_server_inventory() {
    let c = live().await;
    c.add_nodes(vec![
        Node::new("entity", "Mimir", "PostgreSQL server at 192.0.2.55"),
        Node::new("entity", "Heimdal", "OpenLDAP directory server at 192.0.2.50"),
        Node::new("entity", "Saga", "Wiki server at 192.0.2.75"),
        Node::new("entity", "Muninn", "Gitea source code hosting at 192.0.2.53:3000"),
        Node::new("entity", "Sindri", "Development VM with VS Code at 192.0.2.70:3000"),
        Node::new("entity", "Brokkr", "Development VM with VS Code at 192.0.2.71:6006"),
        Node::new("entity", "docling", "Document processing server at 192.0.2.29"),
        Node::new("entity", "Ollama", "Embedding and decision model server at 192.0.2.29"),
    ])
    .await
    .unwrap();

    let hits = c.recall("where is the relational database", RecallOpts::hybrid(3)).await.unwrap();
    eprintln!("query 'where is the relational database':");
    for h in &hits {
        eprintln!("  #{} {} ({:?}) rrf={:.5}", h.rank, h.label, h.via, h.rrf);
    }
    assert_eq!(hits[0].label, "Mimir");

    let hits2 = c.recall("source code hosting", RecallOpts::hybrid(3)).await.unwrap();
    eprintln!("query 'source code hosting':");
    for h in &hits2 {
        eprintln!("  #{} {} ({:?}) rrf={:.5}", h.rank, h.label, h.via, h.rrf);
    }
    assert_eq!(hits2[0].label, "Muninn");
}

#[tokio::test]
#[ignore = "needs the live Ollama server on 192.0.2.29"]
async fn d27_separation_remeasurement_on_graph_content() {
    let e = OllamaEmbedder::new(BASE, MODEL, 1024);
    let texts = vec![
        "database servers on the network".to_string(),          // query
        "Mimir provides PostgreSQL at 192.0.2.55".to_string(), // related
        "Heimdal provides OpenLDAP at 192.0.2.50".to_string(), // related-ish
        "the cat sat on the mat in the garden".to_string(),      // unrelated
    ];
    let v = epistia::Embedder::embed(&e, &texts).await.unwrap();
    let cos = |a: &[f32], b: &[f32]| {
        a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()
            / (a.iter().map(|x| x * x).sum::<f32>().sqrt() * b.iter().map(|x| x * x).sum::<f32>().sqrt())
    };
    let related = cos(&v[0], &v[1]);
    let related2 = cos(&v[0], &v[2]);
    let unrelated = cos(&v[0], &v[3]);
    eprintln!("D27 re-measurement @1024 on graph-shaped content:");
    eprintln!("  related (PostgreSQL): {related:.4}");
    eprintln!("  related-ish (LDAP):   {related2:.4}");
    eprintln!("  unrelated (cat/mat):  {unrelated:.4}");
    eprintln!("  margin: {:.4}", related - unrelated);
    assert!(related > unrelated + 0.2, "separation collapsed: {related} vs {unrelated}");
}
