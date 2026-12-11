//! D46: the db sidecar — `<dbfile>.yaml` travels with the database, any
//! client discovers its providers automatically. Precedence:
//! process config < sidecar < env < builder. Meta (D17) stays the referee.

use epistia::{Config, Epistia, Error};

const SIDECAR: &str = r#"
embedder:
  provider: ollama
  base_url: http://sidecar:11434
  model: sidecar-model
  dim: 4
judge:
  base_url: http://sidecar:11434
  model: sidecar-judge
  timeout_secs: 60
view:            # unknown section — ignored by the core, owned by View
  allow_debug: false
"#;

fn tmpdir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("epistia-sidecar-{tag}-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[tokio::test]
async fn sidecar_discovered_automatically() {
    let d = tmpdir("discover");
    let db = d.join("graph.db");
    std::fs::write(d.join("graph.db.yaml"), SIDECAR).unwrap();
    let c = Epistia::builder().sqlite(&db).build().await.unwrap();
    assert_eq!(c.embedder().unwrap().model(), "sidecar-model");
    assert_eq!(c.judge_provider().unwrap().model(), "sidecar-judge");
    assert!(c.store().node_vec_exists().await); // dim 4 from the sidecar
    std::fs::remove_dir_all(&d).ok();
}

#[tokio::test]
async fn sidecar_beats_process_config_env_beats_sidecar() {
    let d = tmpdir("precedence");
    let db = d.join("graph.db");
    std::fs::write(d.join("graph.db.yaml"), SIDECAR).unwrap();
    let process: Config = toml::from_str(
        "[embedder]\nbase_url = \"http://process:11434\"\nmodel = \"process-model\"\ndim = 4\n",
    )
    .unwrap();
    let c = Epistia::builder().config(process).sqlite(&db).build().await.unwrap();
    assert_eq!(c.embedder().unwrap().model(), "sidecar-model"); // sidecar > process

    // env > sidecar (config-level, synthetic env — no process mutation)
    let mut cfg = Config::default();
    cfg.merge(Config::sidecar_for(&db).unwrap().unwrap());
    cfg.apply_env([("EPISTIA_EMBEDDER_MODEL".into(), "env-model".into())]);
    assert_eq!(cfg.embedder.unwrap().model, "env-model");
    std::fs::remove_dir_all(&d).ok();
}

#[tokio::test]
async fn builder_fields_beat_everything() {
    let d = tmpdir("builder");
    let db = d.join("graph.db");
    std::fs::write(d.join("graph.db.yaml"), SIDECAR).unwrap();
    struct Override;
    #[async_trait::async_trait]
    impl epistia::Embedder for Override {
        fn model(&self) -> &str { "builder-model" }
        fn dim(&self) -> usize { 4 }
        async fn embed(&self, texts: &[String]) -> epistia::Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| vec![1.0, 0.0, 0.0, 0.0]).collect())
        }
    }
    let c = Epistia::builder().sqlite(&db).embedder(Override).build().await.unwrap();
    assert_eq!(c.embedder().unwrap().model(), "builder-model");
    assert_eq!(c.judge_provider().unwrap().model(), "sidecar-judge"); // rest still from sidecar
    std::fs::remove_dir_all(&d).ok();
}

#[tokio::test]
async fn meta_is_the_referee_over_the_sidecar() {
    let d = tmpdir("d17");
    let db = d.join("graph.db");
    std::fs::write(d.join("graph.db.yaml"), SIDECAR).unwrap();
    {
        let _c = Epistia::builder().sqlite(&db).build().await.unwrap(); // meta: dim 4
    }
    // sidecar now claims a different dimension — D17 must refuse
    std::fs::write(d.join("graph.db.yaml"), SIDECAR.replace("dim: 4", "dim: 8")).unwrap();
    let res = Epistia::builder().sqlite(&db).build().await;
    assert!(matches!(res, Err(Error::EmbedderMismatch { .. })));
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn env_ref_expansion_and_missing_var() {
    let d = tmpdir("envref");
    let f = d.join("c.yaml");
    std::fs::write(&f, "judge:\n  base_url: http://x\n  model: m\n  api_key: ${EPISTIA_TEST_SIDECAR_KEY}\n").unwrap();
    std::env::set_var("EPISTIA_TEST_SIDECAR_KEY", "secret-123");
    let cfg = Config::from_file(&f).unwrap();
    assert_eq!(cfg.judge.unwrap().api_key.as_deref(), Some("secret-123"));
    std::env::remove_var("EPISTIA_TEST_SIDECAR_KEY");
    assert!(matches!(Config::from_file(&f), Err(Error::Config(_))));
    std::fs::remove_dir_all(&d).ok();
}

#[test]
fn write_sidecar_roundtrip_and_toml_fallback() {
    let d = tmpdir("write");
    let db = d.join("out.db");
    let mut cfg = Config::default();
    cfg.merge(write_test_cfg());
    cfg.write_sidecar(&db).unwrap();
    assert!(d.join("out.db.yaml").exists());
    let back = Config::sidecar_for(&db).unwrap().unwrap();
    assert_eq!(back.embedder.unwrap().model, "roundtrip-model");
    // .toml sidecar also accepted
    let db2 = d.join("toml.db");
    std::fs::write(d.join("toml.db.toml"), "[judge]\nbase_url = \"http://t\"\nmodel = \"toml-judge\"\n").unwrap();
    assert_eq!(Config::sidecar_for(&db2).unwrap().unwrap().judge.unwrap().model, "toml-judge");
    std::fs::remove_dir_all(&d).ok();
}

fn write_test_cfg() -> Config {
    serde_norway::from_str(
        "embedder:\n  base_url: http://rt:11434\n  model: roundtrip-model\n  dim: 4\n",
    )
    .unwrap()
}
