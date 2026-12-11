//! Phase 3 offline tests: gate semantics (D36/D40), decision logging (D8),
//! budget enforcement (C2/D31) — against a deterministic mock judge, no
//! network (D18). Live verification: `live_judge.rs`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use epistia::judge::{budget, state_sha256, Answer, AnswerValue, Gate, Judge, JudgeCaps, Judgement, QType, ReasonOpts, Usage};
use epistia::{Epistia, Error, Questions, Result};
use serde_json::{json, Value};

struct MockJudge {
    caps: JudgeCaps,
    noul_p: f32,
    choice_probs: Vec<(String, f32)>,
    calls: Arc<AtomicUsize>,
}

impl MockJudge {
    fn kev_like(calls: Arc<AtomicUsize>) -> Self {
        Self {
            caps: JudgeCaps {
                max_choice: 255, min_choice: 1, max_score: 255, min_score: 1,
                max_state_bytes: 128 * 1024, max_batch: 20, max_questions: 64,
            },
            noul_p: 0.9447,
            choice_probs: vec![("saga".into(), 0.98), ("mimir".into(), 0.01), ("none".into(), 0.01)],
            calls,
        }
    }

    fn nimble_like(calls: Arc<AtomicUsize>) -> Self {
        Self {
            caps: JudgeCaps {
                max_choice: 26, min_choice: 2, max_score: 10, min_score: 2,
                max_state_bytes: 64 * 1024, max_batch: 20, max_questions: 64,
            },
            ..Self::kev_like(calls)
        }
    }
}

#[async_trait]
impl Judge for MockJudge {
    fn model(&self) -> &str {
        "mock-judge"
    }

    async fn caps(&self) -> Result<JudgeCaps> {
        Ok(self.caps.clone())
    }

    async fn ask(&self, state: &Value, questions: &Questions, opts: &ReasonOpts) -> Result<Judgement> {
        budget::check(state, questions, &self.caps)?;
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut answers = BTreeMap::new();
        for (id, q) in questions.iter() {
            let answer = match q {
                epistia::judge::Question::Noul { .. } => {
                    let p = self.noul_p;
                    let value = p > 0.5;
                    let margin = (p - 0.5).abs();
                    Answer {
                        qtype: QType::Noul,
                        value: AnswerValue::Bool(value),
                        probability: if value { p } else { 1.0 - p },
                        margin,
                        gate: if margin >= opts.margin { Gate::Accepted } else { Gate::BelowMargin },
                        confidence: p.max(1.0 - p),
                        probabilities: BTreeMap::from([("true".into(), p), ("false".into(), 1.0 - p)]),
                        legend: None,
                    }
                }
                epistia::judge::Question::Choice { .. } => {
                    let probs: BTreeMap<String, f32> = self.choice_probs.iter().cloned().collect();
                    let winner = probs.iter().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0.clone();
                    let p1 = probs[&winner];
                    let p2 = probs.iter().filter(|(k, _)| **k != winner).map(|(_, v)| *v).fold(0.0, f32::max);
                    let margin = p1 - p2;
                    Answer {
                        qtype: QType::Choice,
                        value: AnswerValue::Choice(winner),
                        probability: p1,
                        margin,
                        gate: if margin >= opts.margin { Gate::Accepted } else { Gate::BelowMargin },
                        confidence: 0.97,
                        probabilities: probs,
                        legend: None,
                    }
                }
                epistia::judge::Question::Score { levels, .. } => Answer {
                    qtype: QType::Score,
                    value: AnswerValue::Score(2.5),
                    probability: 0.64,
                    margin: 0.53,
                    gate: if 0.53 >= opts.margin { Gate::Accepted } else { Gate::BelowMargin },
                    confidence: 0.53,
                    probabilities: BTreeMap::from([("2".into(), 0.28), ("3".into(), 0.64)]),
                    legend: Some(levels.iter().enumerate().map(|(i, l)| (i.to_string(), l.clone())).collect()),
                },
            };
            answers.insert(id.clone(), answer);
        }
        Ok(Judgement {
            model: self.model().to_string(),
            answers,
            usage: Usage { input_tokens: 100, output_tokens: 0 },
            state_sha256: state_sha256(state),
            raw_request: json!({"model": "mock-judge", "state": state, "questions": questions.to_json()}).to_string(),
            raw_response: "{\"answers\": \"mock\"}".to_string(),
            decision_id: None,
            duration_ms: 0,
            retried: false,
        })
    }
}

async fn epistia_with(judge: MockJudge) -> Epistia {
    Epistia::builder().sqlite(":memory:").namespace("test").judge(judge).build().await.unwrap()
}

#[tokio::test]
async fn noul_gate_and_probability_semantics() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut j = MockJudge::kev_like(calls.clone());
    j.noul_p = 0.576; // Kev's quantifier error: margin 0.076 → flagged (D36)
    let c = epistia_with(j).await;
    let jud = c.judge(json!("some state"), Questions::new().noul("q", "holds?")).await.unwrap();
    let a = &jud.answers["q"];
    assert_eq!(a.value, AnswerValue::Bool(true));
    assert!((a.probability - 0.576).abs() < 1e-6);
    assert!((a.margin - 0.076).abs() < 1e-6);
    assert_eq!(a.gate, Gate::BelowMargin); // flagged, still returned in full (D39)

    // FALSE answer: probability = 1 − P(true) (v0.11 pin)
    let mut j2 = MockJudge::kev_like(calls.clone());
    j2.noul_p = 0.02;
    let c2 = epistia_with(j2).await;
    let jud2 = c2.judge(json!("state"), Questions::new().noul("q", "holds?")).await.unwrap();
    let a2 = &jud2.answers["q"];
    assert_eq!(a2.value, AnswerValue::Bool(false));
    assert!((a2.probability - 0.98).abs() < 1e-6);
    assert_eq!(a2.gate, Gate::Accepted);
}

#[tokio::test]
async fn choice_margin_is_runner_up_gap_not_binary() {
    let calls = Arc::new(AtomicUsize::new(0));
    // Winner at P=0.40: |P−0.5| = 0.10 would flag it, but the runner-up gap
    // decides (D40). Close runner-up → flagged; distant runner-up → accepted.
    let mut j = MockJudge::kev_like(calls.clone());
    j.choice_probs = vec![("a".into(), 0.40), ("b".into(), 0.10), ("none".into(), 0.30)];
    let c = epistia_with(j).await;
    let jud = c
        .judge(json!("state"), Questions::new().choice_with_none("best", "pick", &[("a", "A"), ("b", "B")]))
        .await
        .unwrap();
    let a = &jud.answers["best"];
    assert_eq!(a.value, AnswerValue::Choice("a".into()));
    assert!((a.margin - 0.10).abs() < 1e-6); // 0.40 − 0.30 (none is runner-up)
    assert_eq!(a.gate, Gate::BelowMargin);

    let mut j2 = MockJudge::kev_like(calls);
    j2.choice_probs = vec![("a".into(), 0.40), ("b".into(), 0.05), ("none".into(), 0.05)];
    let c2 = epistia_with(j2).await;
    let jud2 = c2
        .judge(json!("state"), Questions::new().choice_with_none("best", "pick", &[("a", "A"), ("b", "B")]))
        .await
        .unwrap();
    let a2 = &jud2.answers["best"];
    assert!((a2.margin - 0.35).abs() < 1e-6);
    assert_eq!(a2.gate, Gate::Accepted); // P < 0.5 yet confidently first
}

#[tokio::test]
async fn every_call_logged_and_replayable() {
    let calls = Arc::new(AtomicUsize::new(0));
    let c = epistia_with(MockJudge::kev_like(calls.clone())).await;
    let state = json!({"nodes": [{"id": "n1", "label": "Mimir"}]});
    let jud = c.judge(state.clone(), Questions::new().noul("q", "holds?")).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let id = jud.decision_id.clone().expect("decision logged");
    let rec = c.store().get_decision(&id).await.unwrap().unwrap();
    assert_eq!(rec.namespace.as_deref(), Some("test"));
    assert_eq!(rec.qtype, "noul");
    assert_eq!(rec.state_sha256, state_sha256(&state));
    assert_eq!(rec.model, "mock-judge");
    assert!(rec.request.contains("\"q\""));
    assert!(rec.response.contains("answers"));
}

#[tokio::test]
async fn budget_enforced_before_any_call() {
    let calls = Arc::new(AtomicUsize::new(0));
    let c = epistia_with(MockJudge::nimble_like(calls.clone())).await;
    // 27 options > nimble's discovered 26 (C2) — rejected without a call
    let opts: Vec<(String, Option<String>)> = (0..27).map(|i| (format!("o{i}"), None)).collect();
    let q = Questions::new().choice_dyn("c", "pick", opts);
    let err = c.judge(json!("small"), q).await.unwrap_err();
    assert!(matches!(err, Error::TooManyOptions { got: 27, max: 26 }));
    // oversized state (D31): 61 KiB > 64 − 4 budget
    let big = Value::String("x".repeat(61 * 1024));
    let err2 = c.judge(big, Questions::new().noul("n", "holds?")).await.unwrap_err();
    assert!(matches!(err2, Error::StateTooLarge { .. }));
    assert_eq!(calls.load(Ordering::SeqCst), 0); // nothing reached the model
}

#[tokio::test]
async fn no_judge_errors_and_custom_margin() {
    let c = Epistia::open(":memory:").unwrap();
    assert!(matches!(
        c.judge(json!("s"), Questions::new().noul("q", "x")).await,
        Err(Error::NoJudge)
    ));
    // custom margin: 0.05 lets the 0.076-margin answer through
    let calls = Arc::new(AtomicUsize::new(0));
    let mut j = MockJudge::kev_like(calls);
    j.noul_p = 0.576;
    let c2 = epistia_with(j).await;
    let jud = c2
        .judge_with(json!("s"), Questions::new().noul("q", "x"), ReasonOpts { margin: 0.05, ..Default::default() })
        .await
        .unwrap();
    assert_eq!(jud.answers["q"].gate, Gate::Accepted);
}

#[tokio::test]
async fn judge_caps_persisted_in_meta_across_reopen() {
    struct CountingCapsJudge {
        model: String,
        discover_calls: Arc<AtomicUsize>,
        seeded: Arc<std::sync::Mutex<Option<JudgeCaps>>>,
    }
    #[async_trait]
    impl Judge for CountingCapsJudge {
        fn model(&self) -> &str {
            &self.model
        }
        async fn caps(&self) -> Result<JudgeCaps> {
            if let Some(c) = self.seeded.lock().unwrap().clone() {
                return Ok(c);
            }
            self.discover_calls.fetch_add(1, Ordering::SeqCst);
            Ok(JudgeCaps {
                max_choice: 255, min_choice: 1, max_score: 255, min_score: 1,
                max_state_bytes: 128 * 1024, max_batch: 20, max_questions: 64,
            })
        }
        fn seed_caps(&self, caps: JudgeCaps) {
            *self.seeded.lock().unwrap() = Some(caps);
        }
        async fn ask(&self, state: &Value, questions: &Questions, _opts: &ReasonOpts) -> Result<Judgement> {
            let caps = self.caps().await?;
            budget::check(state, questions, &caps)?;
            Ok(Judgement {
                model: self.model.clone(),
                answers: BTreeMap::new(),
                usage: Usage::default(),
                state_sha256: state_sha256(state),
                raw_request: "{}".into(),
                raw_response: "{}".into(),
                decision_id: None,
                duration_ms: 0,
                retried: false,
            })
        }
    }

    let dir = std::env::temp_dir().join(format!("epistia-caps-meta-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let db = dir.join("t.db");

    // First process: discovers caps once and stores in meta
    let d1 = Arc::new(AtomicUsize::new(0));
    {
        let c = Epistia::builder()
            .sqlite(&db)
            .judge(CountingCapsJudge {
                model: "kev:9b-nvfp4".into(),
                discover_calls: d1.clone(),
                seeded: Arc::new(std::sync::Mutex::new(None)),
            })
            .build()
            .await
            .unwrap();
        let caps = c.judge_provider().unwrap().caps().await.unwrap();
        assert_eq!(caps.max_questions, 64);
        assert_eq!(d1.load(Ordering::SeqCst), 1);
    }

    // Second process with same model: loads from meta without discovering again
    let d2 = Arc::new(AtomicUsize::new(0));
    {
        let c = Epistia::builder()
            .sqlite(&db)
            .judge(CountingCapsJudge {
                model: "kev:9b-nvfp4".into(),
                discover_calls: d2.clone(),
                seeded: Arc::new(std::sync::Mutex::new(None)),
            })
            .build()
            .await
            .unwrap();
        let caps = c.judge_provider().unwrap().caps().await.unwrap();
        assert_eq!(caps.max_questions, 64);
        assert_eq!(d2.load(Ordering::SeqCst), 0);
    }

    // Different model name on the same db: cache miss → discovers fresh caps
    let d3 = Arc::new(AtomicUsize::new(0));
    {
        let c = Epistia::builder()
            .sqlite(&db)
            .judge(CountingCapsJudge {
                model: "nimble-v3:latest".into(),
                discover_calls: d3.clone(),
                seeded: Arc::new(std::sync::Mutex::new(None)),
            })
            .build()
            .await
            .unwrap();
        let _ = c.judge_provider().unwrap().caps().await.unwrap();
        assert_eq!(d3.load(Ordering::SeqCst), 1);
    }

    std::fs::remove_dir_all(&dir).ok();
}
