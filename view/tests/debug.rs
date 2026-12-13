//! V3: review queue + debug actions (VD3 opt-in, core API only).

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use epistia::{Epistia, Edge, Node};
use serde_json::{json, Value};
use tower::ServiceExt;

struct MockJudge;

#[async_trait]
impl epistia::Judge for MockJudge {
    fn model(&self) -> &str {
        "mock-judge"
    }
    async fn caps(&self) -> epistia::Result<epistia::JudgeCaps> {
        Ok(epistia::JudgeCaps {
            max_choice: 255, min_choice: 1, max_score: 255, min_score: 1,
            max_state_bytes: 128 * 1024, max_batch: 20, max_questions: 64,
        })
    }
    async fn ask(&self, state: &Value, questions: &epistia::Questions, opts: &epistia::ReasonOpts) -> epistia::Result<epistia::Judgement> {
        epistia::judge::budget::check(state, questions, &self.caps().await?)?;
        let mut answers = BTreeMap::new();
        let mut raw = serde_json::Map::new();
        for (id, q) in questions.iter() {
            let (a, r) = match q {
                epistia::judge::Question::Noul { .. } => {
                    let p = 0.95f32;
                    let m = (p - 0.5).abs();
                    (
                        epistia::Answer {
                            qtype: epistia::QType::Noul,
                            value: epistia::AnswerValue::Bool(true),
                            probability: p,
                            margin: m,
                            gate: if m >= opts.margin { epistia::Gate::Accepted } else { epistia::Gate::BelowMargin },
                            confidence: p,
                            probabilities: BTreeMap::from([("true".into(), p), ("false".into(), 1.0 - p)]),
                            legend: None,
                        },
                        json!({"type": "noul", "noul": p}),
                    )
                }
                epistia::judge::Question::Choice { options, .. } => {
                    let probs: BTreeMap<String, f32> = options.iter()
                        .map(|(l, _)| (l.clone(), if l == "none" { 0.05 } else { 0.95 }))
                        .collect();
                    let winner = probs.iter().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0.clone();
                    let p1 = probs[&winner];
                    let p2 = probs.iter().filter(|(k, _)| **k != winner).map(|(_, v)| *v).fold(0.0, f32::max);
                    let m = p1 - p2;
                    (
                        epistia::Answer {
                            qtype: epistia::QType::Choice,
                            value: epistia::AnswerValue::Choice(winner.clone()),
                            probability: p1,
                            margin: m,
                            gate: if m >= opts.margin { epistia::Gate::Accepted } else { epistia::Gate::BelowMargin },
                            confidence: 0.9,
                            probabilities: probs.clone(),
                            legend: None,
                        },
                        json!({"type": "choice", "choice": winner, "probabilities": probs, "confidence": 0.9}),
                    )
                }
                epistia::judge::Question::Score { .. } => (
                    epistia::Answer {
                        qtype: epistia::QType::Score,
                        value: epistia::AnswerValue::Score(3.0),
                        probability: 0.9, margin: 0.9, gate: epistia::Gate::Accepted, confidence: 0.9,
                        probabilities: BTreeMap::from([("3".into(), 0.9)]),
                        legend: None,
                    },
                    json!({"type": "score", "score": 3.0, "probabilities": {"3": 0.9}, "confidence": 0.9}),
                ),
            };
            answers.insert(id.clone(), a);
            raw.insert(id.clone(), r);
        }
        Ok(epistia::Judgement {
            model: "mock-judge".into(),
            answers,
            usage: epistia::judge::Usage { input_tokens: 10, output_tokens: 0 },
            state_sha256: epistia::judge::state_sha256(state),
            raw_request: json!({"state": state, "questions": questions.to_json()}).to_string(),
            raw_response: json!({"answers": raw}).to_string(),
            decision_id: None,
            duration_ms: 0,
            retried: false,
        })
    }
}

async fn fixture(judge: bool) -> Arc<Epistia> {
    let mut b = Epistia::builder().sqlite(":memory:").namespace("t");
    if judge {
        b = b.judge(MockJudge);
    }
    let c = b.build().await.unwrap();
    c.add_node(Node::new("entity", "Mimir", "PostgreSQL server").id("a")).await.unwrap();
    c.add_node(Node::new("entity", "Sindri", "Development VM").id("b")).await.unwrap();
    c.add_node(Node::new("relation", "runs on", "subject hosted on object machine").id("r1")).await.unwrap();
    c.add_node(Node::new("relation", "hosted on", "subject runs on object machine hardware").id("r2")).await.unwrap();
    c.add_edge(Edge { id: Some("e-low".into()), ..Edge::proposed("b", "r1", "a") }).await.unwrap();
    c.add_edge(Edge { id: Some("e-new".into()), ..Edge::proposed("a", "r1", "b") }).await.unwrap();
    c.store().set_edge_judgement("t", "e-low", 0.576, "tentative").await.unwrap();
    Arc::new(c)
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
async fn review_queue_splits_flagged_and_unjudged() {
    let c = fixture(false).await;
    let app = epistia_view::router(c, epistia_view::Options::read_only());
    let (s, q) = send(app, get("/api/review?ns=t")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(q["flagged"][0]["id"], "e-low");
    assert!((q["flagged"][0]["margin"].as_f64().unwrap() - 0.076).abs() < 1e-6);
    assert_eq!(q["unjudged"][0]["id"], "e-new");
}

#[tokio::test]
async fn debug_actions_require_allow_debug() {
    let c = fixture(false).await;
    let app = epistia_view::router(c, epistia_view::Options::read_only());
    let (s, e) = send(app.clone(), post("/api/debug/edge/e-low/status", json!({"ns": "t", "status": "confirmed"}))).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    assert!(e["error"].as_str().unwrap().contains("allow-debug"));
    let (s, _) = send(app.clone(), post("/api/debug/unmerge", json!({"ns": "t", "alias_id": "r2"}))).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    let (s, _) = send(app, post("/api/debug/entail", json!({"ns": "t", "edge_ids": ["e-new"]}))).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn human_review_decision_stamps_evidence() {
    let c = fixture(false).await;
    let app = epistia_view::router(c.clone(), epistia_view::Options { allow_debug: true, ..Default::default() });
    let (s, r) = send(app, post("/api/debug/edge/e-low/status", json!({"ns": "t", "status": "confirmed"}))).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r["updated"], true);
    let edge = c.store().get_edge("t", "e-low").await.unwrap().unwrap();
    assert_eq!(edge.status, "confirmed");
    let ev: Value = serde_json::from_str(&edge.evidence.unwrap()).unwrap();
    assert_eq!(ev["human_review"]["status"], "confirmed");
    // judge_p untouched by the human decision
    assert!((edge.judge_p.unwrap() - 0.576).abs() < 1e-6);
}

#[tokio::test]
async fn unmerge_reverses_alias_and_resolution_falls_back() {
    let c = fixture(false).await;
    c.store().add_alias("r2", "r1", 0.95, None).await.unwrap();
    c.add_edge(Edge { id: Some("e-alias".into()), status: epistia::EdgeStatus::Confirmed, ..Edge::proposed("b", "r2", "a") }).await.unwrap();
    let app = epistia_view::router(c.clone(), epistia_view::Options { allow_debug: true, ..Default::default() });
    // resolved view follows the alias
    let before = c.store().resolved_edges_by_ids(&["e-alias".into()]).await.unwrap();
    assert_eq!(before[0].rel_id, "r1");
    let (s, r) = send(app, post("/api/debug/unmerge", json!({"ns": "t", "alias_id": "r2"}))).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r["removed"], true);
    let after = c.store().resolved_edges_by_ids(&["e-alias".into()]).await.unwrap();
    assert_eq!(after[0].rel_id, "r2"); // edges were never rewritten (D21)
}

#[tokio::test]
async fn entail_selection_touches_only_selected_edges() {
    let c = fixture(true).await;
    let app = epistia_view::router(c.clone(), epistia_view::Options { allow_debug: true, ..Default::default() });
    let (s, r) = send(app, post("/api/debug/entail", json!({"ns": "t", "edge_ids": ["e-new"]}))).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(r["results"][0]["edge_id"], "e-new");
    assert_eq!(r["results"][0]["status"], "confirmed");
    let edge = c.store().get_edge("t", "e-low").await.unwrap().unwrap();
    assert!((edge.judge_p.unwrap() - 0.576).abs() < 1e-6); // untouched
    assert_eq!(edge.status, "tentative");
}

#[tokio::test]
async fn ingest_studio_status_auth_and_validation() {
    let c = fixture(false).await;

    // Read-only mode: status & jobs readable, write endpoints forbidden
    let ro = epistia_view::router(c.clone(), epistia_view::Options::read_only());
    let (s, st) = send(ro.clone(), get("/api/ingest/status")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(st["allow_debug"], false);
    assert!(st["llm"]["model"].is_string());

    let (s, jobs) = send(ro.clone(), get("/api/ingest/jobs")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(jobs["jobs"].as_array().unwrap().len(), 0);

    let (s, _) = send(ro.clone(), post("/api/ingest/url", json!({"url": "https://example.com"}))).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    let (s, _) = send(ro, post("/api/ingest/text", json!({"title": "x", "markdown": "hello"}))).await;
    assert_eq!(s, StatusCode::FORBIDDEN);

    // Debug mode: input validation works cleanly
    let rw = epistia_view::router(c, epistia_view::Options { allow_debug: true, ..Default::default() });
    let (s, _) = send(rw.clone(), post("/api/ingest/url", json!({"url": "ftp://example.com/a.md"}))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, _) = send(rw.clone(), post("/api/ingest/text", json!({"title": "empty", "markdown": "   "}))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, _) = send(rw, get("/api/ingest/jobs/nonexistent")).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn multi_db_create_and_switch_with_path_guard() {
    let dir = std::env::temp_dir().join(format!("epistia-view-multidb-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let alpha_path = dir.join("alpha.db");
    let c = Epistia::builder().sqlite(&alpha_path).namespace("n1").build().await.unwrap();
    c.add_node(Node::new("entity", "AlphaNode", "in alpha").id("a1")).await.unwrap();

    let app = epistia_view::router(
        Arc::new(c),
        epistia_view::Options {
            allow_debug: true,
            core_path: Some(alpha_path.clone()),
            db_dir: Some(dir.clone()),
            ..Default::default()
        },
    );

    // List sees alpha
    let (s, list) = send(app.clone(), get("/api/databases")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(list["active_db"], "alpha");
    assert_eq!(list["can_create"], true);
    assert_eq!(list["databases"].as_array().unwrap().len(), 1);

    // Path traversal rejected
    let (s, _) = send(app.clone(), post("/api/databases/create", json!({"name": "../escape"}))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);

    // Create new empty graph beta
    let (s, created) = send(
        app.clone(),
        post("/api/databases/create", json!({"name": "beta", "namespace": "sandbox", "inherit_providers": false})),
    )
    .await;
    assert_eq!(s, StatusCode::CREATED);
    assert_eq!(created["active_db"], "beta");
    assert_eq!(created["databases"].as_array().unwrap().len(), 2);
    assert!(dir.join("beta.db").is_file());

    // Duplicate create rejected with 409
    let (s, _) = send(app.clone(), post("/api/databases/create", json!({"name": "beta"}))).await;
    assert_eq!(s, StatusCode::CONFLICT);

    // Active DB is now beta (0 nodes)
    let (s, ov) = send(app.clone(), get("/api/graph/overview?ns=sandbox")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(ov["node_count"], 0);

    // Switch back to alpha and confirm AlphaNode is immediately visible
    let (s, sw) = send(app.clone(), post("/api/databases/switch", json!({"name": "alpha"}))).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(sw["active_db"], "alpha");
    let (s, ov2) = send(app, get("/api/graph/overview?ns=n1")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(ov2["node_count"], 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn phase3_ask_and_maintenance_endpoints() {
    let c = fixture(true).await;
    // Confirm one edge so Ask choice has confirmed graph context
    c.store().set_edge_status("t", "e-low", "confirmed").await.unwrap();

    // Read-only mode: health, contradictions, dry_run link-variants & ask allowed; mutations blocked
    let ro = epistia_view::router(c.clone(), epistia_view::Options::read_only());
    let (s, h) = send(ro.clone(), get("/api/maintenance/health?ns=t")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h["content_nodes"], 2);
    assert_eq!(h["confirmed_edges"], 1);
    assert_eq!(h["proposed_edges"], 1);

    let (s, con) = send(ro.clone(), get("/api/maintenance/contradictions?ns=t")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(con["contradictions"].as_array().unwrap().len(), 0);

    let (s, dry) = send(
        ro.clone(),
        post("/api/maintenance/link-variants", json!({"ns": "t", "dry_run": true})),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert!(dry["nodes_scanned"].is_number());

    let (s, _) = send(
        ro.clone(),
        post("/api/maintenance/link-variants", json!({"ns": "t", "dry_run": false})),
    )
    .await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    let (s, _) = send(
        ro.clone(),
        post("/api/maintenance/cluster-relations", json!({"ns": "t"})),
    )
    .await;
    assert_eq!(s, StatusCode::FORBIDDEN);

    // Ask Studio direct choice mode returns AskResult + evidence subgraph
    let (s, asked) = send(
        ro,
        post("/api/ask", json!({"question": "PostgreSQL server", "ns": "t", "mode": "choice"})),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert!(asked["result"]["status"].is_string());
    assert!(asked["elements"]["nodes"].is_array());
}

#[tokio::test]
async fn build_summaries_overlay_and_global_summary_ask_endpoint() {
    let c = Arc::new(
        Epistia::builder()
            .sqlite(":memory:")
            .namespace("gsum")
            .build()
            .await
            .unwrap(),
    );
    let rel = c.relation("relates_to", "Related concept").await.unwrap();
    let mut ids = Vec::new();
    for name in ["NodeA", "NodeB", "NodeC", "NodeD"] {
        ids.push(
            c.add_node(Node::new("concept", name, format!("{name} description")))
                .await
                .unwrap(),
        );
    }
    for i in 0..ids.len() {
        for j in (i + 1)..ids.len() {
            let mut e = Edge::proposed(&ids[i], &rel, &ids[j]);
            e.status = epistia::EdgeStatus::Confirmed;
            c.add_edge(e).await.unwrap();
        }
    }

    let app = epistia_view::router(
        c.clone(),
        epistia_view::Options {
            allow_debug: true,
            ..epistia_view::Options::read_only()
        },
    );

    // Build summaries overlay layer offline (use_llm: false -> deterministic extractive fallback)
    let (s, built) = send(
        app.clone(),
        post(
            "/api/maintenance/build-summaries",
            json!({ "ns": "gsum", "use_llm": false, "min_community_size": 3 }),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(built["target_layer"], "summaries");
    assert_eq!(built["summaries_created"], 1);
    assert_eq!(built["links_created"], 4);

    // Query GlobalSummary via /api/ask
    let (s, asked) = send(
        app,
        post(
            "/api/ask",
            json!({
                "question": "What are the main themes?",
                "ns": "gsum",
                "mode": "global_summary",
                "narrate": false
            }),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(asked["result"]["status"], "confident");
    assert_eq!(asked["result"]["data"]["total_summaries"], 1);
    assert!(asked["graph_nodes"].as_u64().unwrap() >= 1);
}

#[tokio::test]
async fn app_state_undo_redo_and_restore_require_debug_and_mutate_cleanly() {
    let c = Arc::new(
        Epistia::builder()
            .sqlite(":memory:")
            .namespace("t")
            .build()
            .await
            .unwrap(),
    );
    let n1 = c
        .add_node(Node::new("concept", "Heffing", "Oude body").slug("heffing"))
        .await
        .unwrap();
    let before = c
        .app()
        .unwrap()
        .capture_graph_bundle(std::slice::from_ref(&n1), &[])
        .await
        .unwrap();
    c.soft_delete_node(&n1).await.unwrap();
    let after = c
        .app()
        .unwrap()
        .capture_graph_bundle(std::slice::from_ref(&n1), &[])
        .await
        .unwrap();
    c.app()
        .unwrap()
        .record_audit_event(epistia::app::NewAuditEvent {
            scope: "step-1".into(),
            actor: "alice".into(),
            origin: "manual".into(),
            action: "concept.delete".into(),
            summary: "Soft-delete Heffing".into(),
            target_ids: vec![n1.clone()],
            meta_json: json!({}),
            before,
            after,
            undoable: true,
            linked_event_id: None,
        })
        .await
        .unwrap();

    // Read-only mode blocks undo, redo, and restore with 403
    let ro = epistia_view::router(c.clone(), epistia_view::Options::read_only());
    let (s, _) = send(ro.clone(), post("/api/app/undo", json!({"ns": "t"}))).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    let (s, _) = send(ro.clone(), post("/api/app/redo", json!({"ns": "t"}))).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    let (s, _) = send(
        ro,
        post(&format!("/api/app/deleted/{n1}/restore"), json!({"ns": "t"})),
    )
    .await;
    assert_eq!(s, StatusCode::FORBIDDEN);

    // Debug mode: Undo restores Heffing, Redo soft-deletes it again
    let rw = epistia_view::router(
        c.clone(),
        epistia_view::Options {
            allow_debug: true,
            ..Default::default()
        },
    );
    let (s, undone) = send(
        rw.clone(),
        post("/api/app/undo", json!({"ns": "t", "actor": "studio-test"})),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(undone["performed"], true);
    assert_eq!(undone["summary"]["can_redo"], true);
    assert!(c.get_node_by_slug("heffing").await.unwrap().is_some());

    let (s, redone) = send(
        rw.clone(),
        post("/api/app/redo", json!({"ns": "t", "actor": "studio-test"})),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(redone["performed"], true);
    assert!(c.get_node_by_slug("heffing").await.unwrap().is_none());

    // Create a replacement node claiming the same slug, then restore n1 via Trash endpoint
    c.add_node(Node::new("concept", "Heffing Nieuw", "Nieuwe body").slug("heffing"))
        .await
        .unwrap();
    let (s, restored) = send(
        rw,
        post(&format!("/api/app/deleted/{n1}/restore"), json!({"ns": "t"})),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(restored["outcome"]["restored"], true);
    assert_eq!(restored["outcome"]["cleared_conflicting_slug"], "heffing");
    assert!(restored["outcome"]["note"].as_str().unwrap().contains("heffing"));
}

#[tokio::test]
async fn settings_config_api_redacts_secrets_saves_sidecar_and_hot_reloads() {
    let dir = std::env::temp_dir().join(format!("epistia-view-cfg-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("demo.db");
    let sidecar_path = dir.join("demo.db.yaml");

    // Pre-write a sidecar with one literal secret and one ${ENV_VAR} ref
    std::fs::write(
        &sidecar_path,
        "embedder:\n  provider: ollama\n  base_url: http://127.0.0.1:11434\n  model: qwen3-embedding:4b\n  dim: 1024\n  api_key: literal-secret-do-not-leak\nllm:\n  base_url: https://openrouter.ai/api/v1\n  model: openai/gpt-4o-mini\n  api_key: ${OPENROUTER_API_KEY}\n",
    )
    .unwrap();

    let c = Arc::new(Epistia::builder().sqlite(&db_path).build().await.unwrap());

    // Read-only mode: GET /api/config works and redacts literal key while keeping ${ENV_VAR}
    let ro = epistia_view::router(
        c.clone(),
        epistia_view::Options {
            allow_debug: false,
            core_path: Some(db_path.clone()),
            db_dir: Some(dir.clone()),
            ..Default::default()
        },
    );
    let (s, cfg) = send(ro.clone(), get("/api/config")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(cfg["effective"]["embedder"]["api_key"], "");
    assert_eq!(cfg["effective"]["embedder"]["api_key_configured"], true);
    assert_eq!(cfg["effective"]["llm"]["api_key"], "${OPENROUTER_API_KEY}");

    // Read-only blocks POST /api/config and POST /api/config/test
    let (s, _) = send(ro.clone(), post("/api/config", json!({"target": "sidecar"}))).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    let (s, _) = send(
        ro,
        post("/api/config/test", json!({"role": "llm", "base_url": "http://127.0.0.1:11434"})),
    )
    .await;
    assert_eq!(s, StatusCode::FORBIDDEN);

    // Debug mode: save calibrated decision-model judge (Kev on Ollama) and hot-reload
    let rw = epistia_view::router(
        c,
        epistia_view::Options {
            allow_debug: true,
            core_path: Some(db_path.clone()),
            db_dir: Some(dir.clone()),
            ..Default::default()
        },
    );
    let (s, saved) = send(
        rw.clone(),
        post(
            "/api/config",
            json!({
                "target": "sidecar",
                "judge": {
                    "enabled": true,
                    "provider": "systemone",
                    "base_url": "http://127.0.0.1:11434",
                    "model": "kev:9b-nvfp4",
                    "default_margin": 0.25
                },
                "reload": true
            }),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(saved["saved"], true);
    assert_eq!(saved["reloaded"], true);

    // /api/store immediately reflects the newly loaded decision-model judge!
    let (s, store) = send(rw, get("/api/store")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(store["judge"]["model"], "kev:9b-nvfp4");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn built_in_demo_seeder_populates_graph_and_isolated_app_state() {
    let dir = std::env::temp_dir().join(format!("epistia-view-demo-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("studio-demo.db");

    let ns = epistia_view::demo::seed_demo_db(&db_path).await.unwrap();
    assert_eq!(ns, "demo");

    let c = Arc::new(Epistia::builder().sqlite(&db_path).namespace(&ns).build().await.unwrap());
    let router = epistia_view::router(c, epistia_view::Options::read_only());

    let (s, ov) = send(router.clone(), get("/api/app/overview?ns=demo")).await;
    assert_eq!(s, StatusCode::OK);
    assert!(ov["total_documents"].as_u64().unwrap() >= 2);
    assert!(!ov["threads"].as_array().unwrap().is_empty());
    assert_eq!(ov["audit_summary"]["can_undo"], true);
    assert_eq!(ov["deleted_count"], 2);

    let (s, gov) = send(router, get("/api/graph/overview?ns=demo")).await;
    assert_eq!(s, StatusCode::OK);
    assert!(gov["node_count"].as_u64().unwrap() >= 6);

    let _ = std::fs::remove_dir_all(&dir);
}

