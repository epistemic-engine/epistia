//! P1: report clusters synonyms from stored vectors, zero model calls;
//! overlay ledger written; core untouched (read-only).

use async_trait::async_trait;
use epistia::{Epistia, Embedder, Node};

struct VecEmbedder;
#[async_trait]
impl Embedder for VecEmbedder {
    fn model(&self) -> &str { "vec-test" }
    fn dim(&self) -> usize { 4 }
    async fn embed(&self, texts: &[String]) -> epistia::Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| {
            let l = t.to_lowercase();
            if l.contains("host") || l.contains("runs on") { vec![1.0, 0.0, 0.0, 0.0] }
            else if l.contains("part") { vec![0.99, 0.05, 0.0, 0.0] }
            else { vec![0.0, 1.0, 0.0, 0.0] }
        }).collect())
    }
}

#[tokio::test]
async fn report_clusters_synonyms_without_model_calls() {
    let dir = std::env::temp_dir().join(format!("epistia-manage-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let db = dir.join("t.db");
    {
        let c = Epistia::builder().sqlite(&db).namespace("t").embedder(VecEmbedder).build().await.unwrap();
        c.add_node(Node::new("relation", "runs on", "subject hosted on object").id("r1")).await.unwrap();
        c.add_node(Node::new("relation", "hosted on", "subject runs on object hardware").id("r2")).await.unwrap();
        c.add_node(Node::new("relation", "part of", "subject is component of object").id("r3")).await.unwrap();
        c.add_node(Node::new("relation", "provides", "subject offers service").id("r4")).await.unwrap();
        c.add_node(Node::new("entity", "Mimir", "db").id("n1")).await.unwrap();
        let _ = c.recall("db", epistia::RecallOpts::text_only(5)).await.unwrap();
        c.store().flush_usage().await;
    }
    let before = std::fs::metadata(&db).unwrap().len();
    let r = epistia_manage::report(&db, &epistia_manage::ReportOpts::default()).unwrap();
    // synonyms r1/r2 cluster; r3 (part) close to host? cos([0.99,0.05],[1,0])=~0.998 >=0.85 → joins r1/r2 cluster!
    // provides distinct. So one cluster {r1,r2,r3}, provides alone (no cluster).
    assert_eq!(r.clusters.len(), 1);
    let ids: Vec<&str> = r.clusters[0].members.iter().map(|m| m.id.as_str()).collect();
    assert!(ids.contains(&"r1") && ids.contains(&"r2"));
    assert!(!ids.contains(&"r4"));
    // coverage: no tags yet → 0 tagged, all unassigned
    assert_eq!(r.coverage.tagged_nodes, 0);
    assert_eq!(r.coverage.unassigned_nodes, r.coverage.total_nodes);
    // usage captured
    assert!(r.usage_total >= 1);
    // overlay created, core file unchanged (read-only)
    assert!(dir.join("t.db.manage.db").exists());
    let after = std::fs::metadata(&db).unwrap().len();
    assert_eq!(before, after, "core db must not be written by report");
    // latest_report reads overlay
    let latest = epistia_manage::latest_report(&db).unwrap();
    assert_eq!(latest.run_id, r.run_id);
    std::fs::remove_dir_all(&dir).ok();
}
