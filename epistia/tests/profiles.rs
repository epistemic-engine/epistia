//! Offline integration tests for TODO #6: Per-DB Hybrid Local/Cloud Profiles & Automatic Fallback.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use epistia::judge::{
    is_fallback_eligible, state_sha256, Answer, AnswerValue, FallbackJudge, Gate, Judge,
    JudgeCaps, Judgement, QType, Questions, ReasonOpts, Usage,
};
use epistia::{Config, Epistia, Error, Node};
use serde_json::{json, Value};

struct FailingJudge {
    model: String,
    calls: Arc<AtomicUsize>,
    fail_mode: &'static str, // "503" | "429" | "400" | "state_too_large"
}

#[async_trait]
impl Judge for FailingJudge {
    fn model(&self) -> &str {
        &self.model
    }
    async fn caps(&self) -> epistia::Result<JudgeCaps> {
        Ok(JudgeCaps {
            max_choice: 26,
            min_choice: 2,
            max_score: 10,
            min_score: 2,
            max_state_bytes: 128 * 1024,
            max_batch: 20,
            max_questions: 64,
        })
    }
    async fn ask(
        &self,
        _state: &Value,
        _questions: &Questions,
        _opts: &ReasonOpts,
    ) -> epistia::Result<Judgement> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        match self.fail_mode {
            "503" => Err(Error::Judge { status: 503, message: "service unavailable".into() }),
            "429" => Err(Error::Judge { status: 429, message: "rate limited".into() }),
            "400" => Err(Error::Judge { status: 400, message: "bad request".into() }),
            "state_too_large" => Err(Error::StateTooLarge { bytes: 99999, budget: 24576 }),
            _ => unreachable!(),
        }
    }
}

struct HealthyLocalJudge {
    model: String,
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl Judge for HealthyLocalJudge {
    fn model(&self) -> &str {
        &self.model
    }
    async fn caps(&self) -> epistia::Result<JudgeCaps> {
        Ok(JudgeCaps {
            max_choice: 12,
            min_choice: 2,
            max_score: 5,
            min_score: 2,
            max_state_bytes: 24 * 1024,
            max_batch: 10,
            max_questions: 16,
        })
    }
    async fn ask(
        &self,
        state: &Value,
        questions: &Questions,
        _opts: &ReasonOpts,
    ) -> epistia::Result<Judgement> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut answers = BTreeMap::new();
        for (qid, _) in questions.iter() {
            let mut probs = BTreeMap::new();
            probs.insert("true".into(), 0.92f32);
            probs.insert("false".into(), 0.08f32);
            answers.insert(
                qid.clone(),
                Answer {
                    qtype: QType::Noul,
                    value: AnswerValue::Bool(true),
                    probability: 0.92,
                    margin: 0.42,
                    gate: Gate::Accepted,
                    confidence: 0.92,
                    probabilities: probs,
                    legend: None,
                },
            );
        }
        Ok(Judgement {
            model: self.model.clone(),
            answers,
            usage: Usage { input_tokens: 50, output_tokens: 0 },
            state_sha256: state_sha256(state),
            raw_request: "{}".into(),
            raw_response: "{}".into(),
            duration_ms: 4,
            retried: false,
            decision_id: None,
        })
    }
}

#[tokio::test]
async fn fallback_judge_trips_circuit_breaker_on_503_and_logs_actual_fallback_model() {
    let p_calls = Arc::new(AtomicUsize::new(0));
    let f_calls = Arc::new(AtomicUsize::new(0));
    let primary = Arc::new(FailingJudge {
        model: "cloud/jev-1.14".into(),
        calls: p_calls.clone(),
        fail_mode: "503",
    });
    let fallback = Arc::new(HealthyLocalJudge {
        model: "local/kev:9b-nvfp4".into(),
        calls: f_calls.clone(),
    });
    let fb = FallbackJudge::new(primary, fallback, Duration::from_secs(60));

    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("fb_test")
        .judge(fb)
        .build()
        .await
        .unwrap();
    c.add_node(Node::new("topic", "Mimir", "PostgreSQL host")).await.unwrap();

    // 1st call: primary fails with 503 -> falls back to local/kev:9b-nvfp4 & logs decision.model honestly!
    let qs = Questions::new().noul("q1", "Mimir is a PostgreSQL host.");
    let j1 = epistia::reason::ask_logged(
        c.store(),
        c.judge_provider().unwrap().as_ref(),
        "fb_test",
        &json!({"note": "test"}),
        &qs,
        &ReasonOpts::default(),
    )
    .await
    .unwrap();
    assert_eq!(j1.model, "local/kev:9b-nvfp4");
    assert_eq!(p_calls.load(Ordering::SeqCst), 1);
    assert_eq!(f_calls.load(Ordering::SeqCst), 1);

    // Verify SQLite decision table recorded the ACTUAL answering fallback model!
    let logged_model = c
        .store()
        .get_decision(j1.decision_id.as_deref().unwrap())
        .await
        .unwrap()
        .unwrap()
        .model;
    assert_eq!(logged_model, "local/kev:9b-nvfp4");

    // 2nd call within cooldown: goes straight to fallback with 0 calls to primary!
    let j2 = epistia::reason::ask_logged(
        c.store(),
        c.judge_provider().unwrap().as_ref(),
        "fb_test",
        &json!({"note": "test2"}),
        &qs,
        &ReasonOpts::default(),
    )
    .await
    .unwrap();
    assert_eq!(j2.model, "local/kev:9b-nvfp4");
    assert_eq!(p_calls.load(Ordering::SeqCst), 1, "circuit-breaker must skip primary during cooldown");
    assert_eq!(f_calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn fallback_judge_never_masks_semantic_or_400_errors() {
    assert!(is_fallback_eligible(&Error::Judge { status: 429, message: "rate".into() }));
    assert!(is_fallback_eligible(&Error::Judge { status: 503, message: "down".into() }));
    assert!(!is_fallback_eligible(&Error::Judge { status: 400, message: "bad".into() }));
    assert!(!is_fallback_eligible(&Error::Judge { status: 422, message: "invalid".into() }));
    assert!(!is_fallback_eligible(&Error::StateTooLarge { bytes: 100, budget: 50 }));
    assert!(!is_fallback_eligible(&Error::QuantifiedClaim { claim: "all x".into() }));

    for mode in ["400", "state_too_large"] {
        let p_calls = Arc::new(AtomicUsize::new(0));
        let f_calls = Arc::new(AtomicUsize::new(0));
        let fb = FallbackJudge::new(
            Arc::new(FailingJudge {
                model: "cloud/jev".into(),
                calls: p_calls.clone(),
                fail_mode: mode,
            }),
            Arc::new(HealthyLocalJudge {
                model: "local/kev".into(),
                calls: f_calls.clone(),
            }),
            Duration::from_secs(60),
        );
        let res = fb
            .ask(&json!({}), &Questions::new().noul("q", "x"), &ReasonOpts::default())
            .await;
        assert!(res.is_err(), "mode={mode} must return error, not fall back");
        assert!(!fb.is_tripped(), "mode={mode} must not trip circuit breaker");
        assert_eq!(f_calls.load(Ordering::SeqCst), 0);
    }
}

#[tokio::test]
async fn per_db_profiles_yaml_handles_cloud_fallback_private_none_and_builder_override() {
    let dir = std::env::temp_dir().join(format!("epistia-profiles-test-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let db = dir.join("research.db");
    let yaml = r#"
store:
  namespace: research
profile: cloud
fallback_profile: local
fallback_cooldown_secs: 45
judge:
  default_margin: 0.25
  tag_threshold: 0.88
profiles:
  cloud:
    judge:
      base_url: https://openrouter.ai/api/alpha/decisions
      model: typesafe/jev-1.14
      api_key: ${EPISTIA_TEST_MISSING_OPENROUTER_KEY_XYZ}
      max_state_bytes: 131072
    llm:
      base_url: https://api.deepseek.com
      model: deepseek-chat
      api_key: ${EPISTIA_TEST_MISSING_DEEPSEEK_KEY_XYZ}
  local:
    judge:
      base_url: http://127.0.0.1:11434
      model: kev:9b-nvfp4
      max_state_bytes: 24576
    llm:
      base_url: http://127.0.0.1:8910
      model: qwen-3.8-27B-Q4
"#;
    std::fs::write(dir.join("research.db.yaml"), yaml).unwrap();

    // 1) Cloud API key missing + fallback_profile=local -> promotes local judge & inherits top-level margin/tag_threshold!
    let c = Epistia::builder().sqlite(&db).build().await.unwrap();
    assert_eq!(c.active_profile(), Some("cloud"));
    assert_eq!(c.fallback_profile(), Some("local"));
    assert_eq!(c.available_profiles(), &["cloud".to_string(), "local".to_string()]);
    assert_eq!(c.judge_provider().unwrap().model(), "kev:9b-nvfp4");
    assert!((c.default_margin() - 0.25).abs() < 1e-6);
    assert!((c.default_tag_threshold() - 0.88).abs() < 1e-6);

    // 2) Explicit builder.profile("local") selects local directly
    let c_local = Epistia::builder().sqlite(&db).profile("local").build().await.unwrap();
    assert_eq!(c_local.active_profile(), Some("local"));
    assert_eq!(c_local.fallback_profile(), None, "fallback == active must collapse to None");
    assert_eq!(c_local.judge_provider().unwrap().model(), "kev:9b-nvfp4");

    // 3) Private DB with fallback_profile: none disables fallback cleanly
    let mut priv_cfg = Config::sidecar_for(&db).unwrap().unwrap();
    priv_cfg.profile = Some("local".into());
    priv_cfg.fallback_profile = Some("none".into());
    assert_eq!(priv_cfg.effective_fallback_profile(), None);
    let (p_llm, f_llm, cd) = priv_cfg.resolve_llm_configs().unwrap();
    assert_eq!(p_llm.unwrap().model.as_deref(), Some("qwen-3.8-27B-Q4"));
    assert!(f_llm.is_none());
    assert_eq!(cd, Duration::from_secs(45));

    // 4) Unknown profile errors cleanly
    let err = Epistia::builder().sqlite(&db).profile("nonexistent").build().await;
    assert!(matches!(err, Err(Error::Config(_))));

    let _ = std::fs::remove_dir_all(&dir);
}
