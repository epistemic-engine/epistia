//! Phase 5: configuration precedence (file < env < builder, §9) and
//! provider construction from config — all offline (no HTTP at build time).

use epistia::{Config, Epistia, Embedder, Node, RecallOpts, Result};
use async_trait::async_trait;

const TOML: &str = r#"
[store]
sqlite = ":memory:"
namespace = "from-file"

[embedder]
base_url = "http://file:11434"
model = "file-model"
dim = 4

[judge]
base_url = "http://file:11434"
model = "file-judge"
timeout_secs = 60
"#;

struct TinyEmbedder;

#[async_trait]
impl Embedder for TinyEmbedder {
    fn model(&self) -> &str { "builder-model" }
    fn dim(&self) -> usize { 4 }
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|_| vec![1.0, 0.0, 0.0, 0.0]).collect())
    }
}

#[tokio::test]
async fn config_builds_providers_without_network() {
    let cfg: Config = toml::from_str(TOML).unwrap();
    let c = Epistia::from_config(cfg).await.unwrap();
    assert_eq!(c.namespace(), "from-file");
    assert_eq!(c.embedder().unwrap().model(), "file-model");
    assert_eq!(c.judge_provider().unwrap().model(), "file-judge");
    // meta guards ran at build (D17): node_vec exists at dim 4
    assert!(c.store().node_vec_exists().await);
    // graph + text search work without any provider call (D18) —
    // write through the store (the facade would embed via HTTP)
    c.store().add_node("from-file", Node::new("entity", "Mimir", "PostgreSQL server")).await.unwrap();
    assert_eq!(c.recall("postgresql", RecallOpts::text_only(5)).await.unwrap().len(), 1);
}

#[tokio::test]
async fn builder_wins_over_config() {
    let cfg: Config = toml::from_str(TOML).unwrap();
    let c = Epistia::builder()
        .config(cfg)
        .sqlite(":memory:")
        .namespace("from-builder")
        .embedder(TinyEmbedder)
        .build()
        .await
        .unwrap();
    assert_eq!(c.namespace(), "from-builder");
    // builder embedder replaced the config one — meta holds the builder model
    assert_eq!(c.embedder().unwrap().model(), "builder-model");
    let meta = c.store().meta_all().await.unwrap();
    assert_eq!(meta.get("embedding_model").map(String::as_str), Some("builder-model"));
    // config judge survives (not overridden)
    assert_eq!(c.judge_provider().unwrap().model(), "file-judge");
}

#[tokio::test]
async fn env_overrides_apply_through_load_logic() {
    let mut cfg: Config = toml::from_str(TOML).unwrap();
    cfg.apply_env([
        ("EPISTIA_NAMESPACE".into(), "from-env".into()),
        ("EPISTIA_JUDGE_MODEL".into(), "env-judge".into()),
    ]);
    let c = Epistia::from_config(cfg).await.unwrap();
    assert_eq!(c.namespace(), "from-env");
    assert_eq!(c.judge_provider().unwrap().model(), "env-judge");
}

#[tokio::test]
async fn from_file_roundtrip() {
    let dir = std::env::temp_dir().join(format!("epistia-cfg-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("epistia.toml");
    std::fs::write(&path, TOML).unwrap();
    let cfg = Config::from_file(&path).unwrap();
    assert_eq!(cfg.store.namespace.as_deref(), Some("from-file"));
    std::fs::remove_dir_all(&dir).ok();
}
