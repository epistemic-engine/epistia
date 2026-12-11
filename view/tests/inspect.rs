//! V2: decision inspector (rendered state, distributions, replay diff) and
//! reason inspector (pruned ghosts, winner, p_relevant) — offline.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use epistia::{Epistia, Decision, Edge, EdgeStatus, Node};
use serde_json::{json, Value};
use tower::ServiceExt;

struct MockJudge {
    noul_p: f32,
    max_state: usize,
}

#[async_trait]
impl epistia::Judge for MockJudge {
    fn model(&self) -> &str {
        "mock-judge"
    }
    async fn caps(&self) -> epistia::Result<epistia::JudgeCaps> {
        Ok(epistia::JudgeCaps {
            max_choice: 255, min_choice: 1, max_score: 255, min_score: 1,
            max_state_bytes: self.max_state, max_batch: 20, max_questions: 64,
        })
    }
    async fn ask(&self, state: &Value, questions: &epistia::Questions, opts: &epistia::ReasonOpts) -> epistia::Result<epistia::Judgement> {
        epistia::judge::budget::check(state, questions, &self.caps().await?)?;
        let mut answers = BTreeMap::new();
        let mut raw_answers = serde_json::Map::new();
        for (id, q) in questions.iter() {
            let a = match q {
                epistia::judge::Question::Noul { .. } => {
                    let p = self.noul_p;
                    let m = (p - 0.5).abs();
                    epistia::Answer {
                        qtype: epistia::QType::Noul,
                        value: epistia::AnswerValue::Bool(p > 0.5),
                        probability: if p > 0.5 { p } else { 1.0 - p },
                        margin: m,
                        gate: if m >= opts.margin { epistia::Gate::Accepted } else { epistia::Gate::BelowMargin },
                        confidence: p.max(1.0 - p),
                        probabilities: BTreeMap::from([("true".into(), p), ("false".into(), 1.0 - p)]),
                        legend: None,
                    }
                }
                epistia::judge::Question::Choice { options, .. } => {
                    let probs: BTreeMap<String, f32> = options.iter()
                        .map(|(l, _)| (l.clone(), if l == "none" { 0.1 } else { 0.8 }))
                        .collect();
                    let winner = probs.iter().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0.clone();
                    let p1 = probs[&winner];
                    let p2 = probs.iter().filter(|(k, _)| **k != winner).map(|(_, v)| *v).fold(0.0, f32::max);
                    let m = p1 - p2;
                    epistia::Answer {
                        qtype: epistia::QType::Choice,
                        value: epistia::AnswerValue::Choice(winner),
                        probability: p1,
                        margin: m,
                        gate: if m >= opts.margin { epistia::Gate::Accepted } else { epistia::Gate::BelowMargin },
                        confidence: 0.9,
                        probabilities: probs,
                        legend: None,
                    }
                }
                epistia::judge::Question::Score { .. } => epistia::Answer {
                    qtype: epistia::QType::Score,
                    value: epistia::AnswerValue::Score(3.0),
                    probability: 0.9, margin: 0.9, gate: epistia::Gate::Accepted, confidence: 0.9,
                    probabilities: BTreeMap::from([("3".into(), 0.9)]),
                    legend: None,
                },
            };
            answers.insert(id.clone(), a);
            // raw wire format, as the real backend returns (for replay diffs)
            let raw = match q {
                epistia::judge::Question::Noul { .. } => json!({"type": "noul", "noul": self.noul_p}),
                epistia::judge::Question::Choice { options, .. } => {
                    let probs: serde_json::Map<String, Value> = options.iter()
                        .map(|(l, _)| (l.clone(), json!(if l == "none" { 0.1 } else { 0.8 })))
                        .collect();
                    let winner = probs.iter().max_by(|a, b| a.1.as_f64().unwrap().total_cmp(&b.1.as_f64().unwrap())).unwrap().0.clone();
                    json!({"type": "choice", "choice": winner, "probabilities": probs, "confidence": 0.9})
                }
                epistia::judge::Question::Score { .. } => json!({"type": "score", "score": 3.0, "probabilities": {"3": 0.9}, "confidence": 0.9}),
            };
            raw_answers.insert(id.clone(), raw);
        }
        Ok(epistia::Judgement {
            model: "mock-judge".into(),
            answers,
            usage: epistia::judge::Usage { input_tokens: 10, output_tokens: 0 },
            state_sha256: epistia::judge::state_sha256(state),
            raw_request: json!({"state": state, "questions": questions.to_json()}).to_string(),
            raw_response: json!({"answers": raw_answers, "usage": {"input_tokens": 10, "output_tokens": 0}}).to_string(),
            decision_id: None,
            duration_ms: 0,
            retried: false,
        })
    }
}

async fn fixture_with_decision() -> (Arc<Epistia>, String) {
    let c = Epistia::builder().sqlite(":memory:").namespace("t").build().await.unwrap();
    c.add_node(Node::new("entity", "Mimir", "PostgreSQL server").id("a")).await.unwrap();
    c.add_node(Node::new("entity", "Sindri", "Development VM").id("b")).await.unwrap();
    let r = c.add_node(Node::new("relation", "runs on", "subject hosted on object").id("r")).await.unwrap();
    c.add_edge(Edge { id: Some("e1".into()), status: EdgeStatus::Confirmed, ..Edge::proposed("b", &r, "a") }).await.unwrap();
    // an archived decision, as the core would log it
    let request = json!({
        "model": "old-model",
        "state": {"nodes": [
            {"id": "a", "label": "Mimir", "kind": "entity", "body": "PostgreSQL server"},
            {"id": "b", "label": "Sindri", "kind": "entity", "body": "Development VM"},
            {"id": "r", "label": "runs on", "kind": "relation", "body": "subject hosted on object"}],
            "edges": [{"id": "e1", "src": "b", "dst": "a", "relation": {"label": "runs on", "body": "subject hosted on object"}, "status": "proposed"}]},
        "questions": {"q1": {"type": "noul", "instructions": "does b run on a?",
            "criteria": {"true": "supported", "false": "not supported"}}}
    });
    let response = json!({"answers": {"q1": {"type": "noul", "noul": 0.9}}, "usage": {"input_tokens": 50, "output_tokens": 0}});
    let id = "dec-1".to_string();
    c.store().log_decision(&Decision {
        id: id.clone(),
        namespace: Some("t".into()),
        qtype: "noul".into(),
        state_sha256: epistia::judge::state_sha256(request.get("state").unwrap()),
        model: "old-model".into(),
        request: request.to_string(),
        response: response.to_string(),
    }).await.unwrap();
    (Arc::new(c), id)
}

async fn send(app: axum::Router, req: Request<Body>) -> (StatusCode, Value) {
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

fn get(uri: &str) -> Request<Body> {
    Request::builder().uri(uri).body(Body::empty()).unwrap()
}

fn post(uri: &str, body: Value) -> Request<Body> {
    Request::builder().uri(uri).method("POST").header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()
}

#[tokio::test]
async fn decision_list_and_rendered_state() {
    let (c, id) = fixture_with_decision().await;
    let app = epistia_view::router(c, epistia_view::Options::read_only());
    let (s, list) = send(app.clone(), get("/api/decisions?ns=t")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(list["decisions"][0]["id"], json!(id));
    assert_eq!(list["decisions"][0]["questions"][0], "q1");

    let (s, d) = send(app, get(&format!("/api/decisions/{id}"))).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(d["state_view"]["kind"], "graph");
    assert_eq!(d["state_view"]["elements"]["nodes"].as_array().unwrap().len(), 3);
    assert_eq!(d["state_view"]["elements"]["edges"][0]["data"]["relation"], "runs on");
    // D40 display: noul 0.9 -> margin 0.4, accepted
    assert_eq!(d["answers"]["q1"]["gate"], "accepted");
    assert!((d["answers"]["q1"]["margin"].as_f64().unwrap() - 0.4).abs() < 1e-6);
    assert_eq!(d["model"], "old-model");
}

#[tokio::test]
async fn replay_and_reason_need_a_judge() {
    let (c, id) = fixture_with_decision().await;
    let app = epistia_view::router(c, epistia_view::Options::read_only());
    let (s, e) = send(app.clone(), post("/api/replay", json!({"decision_id": id}))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(e["error"].as_str().unwrap().contains("judge"));
    let (s, _) = send(app, post("/api/reason", json!({"query": "x", "ns": "t"}))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn replay_diff_against_mock_judge() {
    let (orig, oid) = fixture_with_decision().await;
    let d = epistia_view::service::decision_detail(&orig, &oid, 0.2).await.unwrap();
    let c = Arc::new(Epistia::builder().sqlite(":memory:").namespace("t").judge(MockJudge { noul_p: 0.6, max_state: 128 * 1024 }).build().await.unwrap());
    c.store().log_decision(&Decision {
        id: oid.clone(),
        namespace: Some("t".into()),
        qtype: "noul".into(),
        state_sha256: d["state_sha256"].as_str().unwrap().into(),
        model: "old-model".into(),
        request: d["request"].to_string(),
        response: d["response"].to_string(),
    }).await.unwrap();
    let app = epistia_view::router(c, epistia_view::Options::read_only());
    let (s, r) = send(app, post("/api/replay", json!({"decision_id": oid}))).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r["diff"][0]["changed"], true); // 0.9 archived vs 0.6 mock
    assert!((r["diff"][0]["old"]["probability"].as_f64().unwrap() - 0.9).abs() < 1e-6);
    assert!((r["diff"][0]["new"]["probability"].as_f64().unwrap() - 0.6).abs() < 1e-6);
    assert!(!r["new_decision"].as_str().unwrap().is_empty()); // replay logged (D8)
}

#[tokio::test]
async fn reason_inspector_pruned_ghosts_and_winner() {
    let c = Epistia::builder().sqlite(":memory:").namespace("t")
        .judge(MockJudge { noul_p: 0.9, max_state: 12 * 1024 })
        .build().await.unwrap();
    let filler = "x ".repeat(600);
    for i in 0..6 {
        let body = if i == 0 { format!("database {filler}") } else { filler.clone() };
        c.add_node(Node::new("entity", format!("s{i}"), &body).id(format!("s{i}"))).await.unwrap();
    }
    let r = c.add_node(Node::new("relation", "runs on", "hosted on").id("r")).await.unwrap();
    for pair in ["s0", "s1", "s2", "s3", "s4"].windows(2) {
        c.add_edge(Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(pair[0], &r, pair[1]) }).await.unwrap();
    }
    let app = epistia_view::router(Arc::new(c), epistia_view::Options::read_only());
    let (s, r) = send(app, post("/api/reason", json!({"query": "database", "ns": "t", "hops": 5}))).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r["answer"]["value"], "s0");
    assert_eq!(r["answer"]["gate"], "accepted");
    assert!(!r["pruned"].as_array().unwrap().is_empty());
    let ghosts: Vec<&Value> = r["elements"]["nodes"].as_array().unwrap().iter()
        .filter(|n| n["data"]["pruned"] == true).collect();
    assert_eq!(ghosts.len(), r["pruned"].as_array().unwrap().len());
    let winners: Vec<&Value> = r["elements"]["nodes"].as_array().unwrap().iter()
        .filter(|n| n["data"]["winner"] == true).collect();
    assert_eq!(winners.len(), 1);
    assert!(r["hits"][0]["p_relevant"].as_f64().is_some());
    assert!(!r["provenance"]["decision_id"].as_str().unwrap().is_empty());
}
