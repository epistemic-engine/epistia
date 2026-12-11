//! P2: tag layer structural tests (degraded-safe assign, induce, integrity,
//! inverse-sugar normalization, calibration, action reuse). Positive judge
//! assignment is verified live (real Kev) since config builds a real judge.

use epistia::{Epistia, Node};

async fn core(dir: &std::path::Path) -> Epistia {
    let c = Epistia::builder().sqlite(dir.join("t.db")).namespace("t").build().await.unwrap();
    c.add_node(Node::new("relation", "runs on", "subject hosted on object").id("r1")).await.unwrap();
    c.add_node(Node::new("relation", "hosts", "object provides environment for subject").id("r2")).await.unwrap();
    c.store().add_inverse("r1", "r2", 1.0, None).await.unwrap();
    c
}

#[tokio::test]
async fn induce_creates_label_node_and_version() {
    let dir = std::env::temp_dir().join(format!("epistia-tags-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let db = dir.join("t.db");
    { let _c = core(&dir).await; }
    let id = epistia_manage::tags::induce_label(&db, "hosting", "Direction: subject→object. The subject is hosted on the object.", true).await.unwrap();
    let tags = epistia_manage::tags::list_tags(&db).await.unwrap();
    assert_eq!(tags.len(), 1);
    assert_eq!(tags[0].id, id);
    assert!(tags[0].directional);
    assert_eq!(tags[0].threshold, epistia_manage::tags::DEFAULT_TAG_THRESHOLD);
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn assign_degraded_safe_no_judge() {
    let dir = std::env::temp_dir().join(format!("epistia-tags-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let db = dir.join("t.db");
    { let _c = core(&dir).await; }
    epistia_manage::tags::induce_label(&db, "hosting", "subject hosted on object", true).await.unwrap();
    // no judge configured (no sidecar) → assign leaves unassigned, returns 0
    let n = epistia_manage::tags::assign(&db).await.unwrap();
    assert_eq!(n, 0);
    let members = epistia_manage::tags::tag_members(&db, &epistia_manage::tags::list_tags(&db).await.unwrap()[0].id).unwrap();
    assert!(members.is_empty());
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn integrity_flags_same_orientation_inverse_pair() {
    let dir = std::env::temp_dir().join(format!("epistia-tags-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let db = dir.join("t.db");
    { let _c = core(&dir).await; }
    let lid = epistia_manage::tags::induce_label(&db, "hosting", "subject hosted on object", true).await.unwrap();
    // manually assign both inverses with SAME orientation → integrity mismatch
    let ov = rusqlite::Connection::open(dir.join("t.db.manage.db")).unwrap();
    for r in ["r1", "r2"] {
        ov.execute("INSERT INTO node_label(node_id,label_id,orientation,p,source) VALUES (?1,?2,'forward',0.95,'test')", rusqlite::params![r, lid]).unwrap();
    }
    let m = epistia_manage::tags::check_integrity(&db).await.unwrap();
    assert_eq!(m.len(), 1);
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn calibration_and_threshold() {
    let dir = std::env::temp_dir().join(format!("epistia-tags-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let db = dir.join("t.db");
    { let _c = core(&dir).await; }
    let lid = epistia_manage::tags::induce_label(&db, "hosting", "subject hosted on object", true).await.unwrap();
    epistia_manage::tags::add_calibration(&db, "r1", &lid, true).unwrap();
    epistia_manage::tags::set_threshold(&db, &lid, 0.8).unwrap();
    let tags = epistia_manage::tags::list_tags(&db).await.unwrap();
    assert_eq!(tags[0].threshold, 0.8);
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn action_reuse_suggests_prior_tags() {
    let dir = std::env::temp_dir().join(format!("epistia-tags-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let c = Epistia::builder().sqlite(dir.join("t.db")).namespace("t").build().await.unwrap();
    c.store().record_action(&[1.0, 0.0, 0.0, 0.0], &["tagA".into(), "tagB".into()]).await.unwrap();
    let sug = c.store().action_suggestions(&[0.99, 0.05, 0.0, 0.0], 5).await;
    assert_eq!(sug.len(), 1);
    assert!(sug[0].0.contains(&"tagA".to_string()));
    assert!(sug[0].1 > 0.5);
    // dissimilar query → no suggestion
    let none = c.store().action_suggestions(&[0.0, 1.0, 0.0, 0.0], 5).await;
    assert!(none.is_empty());
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn assign_chunks_questions_to_max_questions() {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use epistia::judge::{budget, state_sha256, Answer, AnswerValue, Gate, Judge, JudgeCaps, Judgement, QType, Question, ReasonOpts, Usage};

    struct ChunkCheckingJudge {
        max_questions: u16,
        calls: Arc<AtomicUsize>,
        batch_sizes: Arc<Mutex<Vec<usize>>>,
    }

    #[async_trait::async_trait]
    impl Judge for ChunkCheckingJudge {
        fn model(&self) -> &str { "mock-chunk-judge" }
        async fn caps(&self) -> epistia::Result<JudgeCaps> {
            Ok(JudgeCaps {
                max_choice: 255, min_choice: 1, max_score: 255, min_score: 1,
                max_state_bytes: 128 * 1024, max_batch: 20, max_questions: self.max_questions,
            })
        }
        async fn ask(&self, state: &serde_json::Value, questions: &epistia::Questions, opts: &ReasonOpts) -> epistia::Result<Judgement> {
            budget::check(state, questions, &self.caps().await?)?;
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.batch_sizes.lock().unwrap().push(questions.len());
            let mut answers = BTreeMap::new();
            for (id, q) in questions.iter() {
                let a = match q {
                    Question::Choice { .. } => Answer {
                        qtype: QType::Choice,
                        value: AnswerValue::Choice("forward".into()),
                        probability: 0.95,
                        margin: 0.90,
                        gate: Gate::Accepted,
                        confidence: 0.95,
                        probabilities: BTreeMap::from([("forward".into(), 0.95), ("flipped".into(), 0.03), ("none".into(), 0.02)]),
                        legend: None,
                    },
                    Question::Noul { .. } => Answer {
                        qtype: QType::Noul,
                        value: AnswerValue::Bool(true),
                        probability: 0.95,
                        margin: 0.45,
                        gate: if 0.45 >= opts.margin { Gate::Accepted } else { Gate::BelowMargin },
                        confidence: 0.95,
                        probabilities: BTreeMap::from([("true".into(), 0.95), ("false".into(), 0.05)]),
                        legend: None,
                    },
                    Question::Score { .. } => unreachable!(),
                };
                answers.insert(id.clone(), a);
            }
            Ok(Judgement {
                model: self.model().into(),
                answers,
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

    let dir = std::env::temp_dir().join(format!("epistia-tags-chunk-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let db = dir.join("t.db");

    // 4 relations × 2 tags = 8 questions; judge allows at most 3 questions per request → 3 batches (3, 3, 2)
    let calls = Arc::new(AtomicUsize::new(0));
    let batch_sizes = Arc::new(Mutex::new(Vec::new()));
    let c = Epistia::builder()
        .sqlite(&db)
        .namespace("t")
        .judge(ChunkCheckingJudge {
            max_questions: 3,
            calls: calls.clone(),
            batch_sizes: batch_sizes.clone(),
        })
        .build()
        .await
        .unwrap();
    for i in 0..4 {
        c.add_node(Node::new("relation", format!("rel_{i}"), format!("relation body {i}")).id(format!("r{i}"))).await.unwrap();
    }
    epistia_manage::tags::induce_label(&db, "hosting", "Direction: subject→object.", true).await.unwrap();
    epistia_manage::tags::induce_label(&db, "infra", "Infrastructure category", false).await.unwrap();

    let n = epistia_manage::tags::assign_with(&db, &c).await.unwrap();
    assert_eq!(n, 8);
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert_eq!(*batch_sizes.lock().unwrap(), vec![3, 3, 2]);
    std::fs::remove_dir_all(&dir).ok();
}
