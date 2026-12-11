//! V1 router tests: API correctness, auth (VD8), SPA fallback — all offline.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use epistia::{Epistia, Edge, EdgeStatus, Node};
use tower::ServiceExt;

async fn fixture() -> Arc<Epistia> {
    let c = Epistia::builder().sqlite(":memory:").namespace("t").build().await.unwrap();
    let a = c.add_node(Node::new("entity", "Mimir", "PostgreSQL server").id("a")).await.unwrap();
    let b = c.add_node(Node::new("entity", "Sindri", "Development VM").id("b")).await.unwrap();
    let r = c.add_node(Node::new("relation", "runs on", "subject hosted on object").id("r")).await.unwrap();
    c.add_edge(Edge { id: Some("e1".into()), status: EdgeStatus::Confirmed, ..Edge::proposed(&b, &r, &a) }).await.unwrap();
    Arc::new(c)
}

async fn get(app: axum::Router, uri: &str) -> (StatusCode, serde_json::Value) {
    let resp = app.oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap()).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    let v = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
    (status, v)
}

async fn post_json(
    app: axum::Router,
    uri: &str,
    body: serde_json::Value,
) -> (StatusCode, serde_json::Value) {
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    let v = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
    (status, v)
}

#[tokio::test]
async fn store_search_node_neighborhood() {
    let c = fixture().await;
    let app = epistia_view::router(c, epistia_view::Options::read_only());

    let (s, store) = get(app.clone(), "/api/store").await;
    assert_eq!(s, StatusCode::OK);
    assert!(store["namespaces"].as_array().unwrap().iter().any(|n| n == "t"));
    assert_eq!(store["read_only"], true);

    let (s, hits) = get(app.clone(), "/api/search?q=postgresql&ns=t").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(hits["hits"][0]["id"], "a");

    let (s, node) = get(app.clone(), "/api/node/a?ns=t").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(node["node"]["label"], "Mimir");
    assert_eq!(node["edges"][0]["relation"], "runs on");
    assert_eq!(node["edges"][0]["status"], "confirmed");

    let (s, hood) = get(app.clone(), "/api/node/b/neighborhood?ns=t&hops=2").await;
    assert_eq!(s, StatusCode::OK);
    let nodes = hood["elements"]["nodes"].as_array().unwrap();
    assert!(nodes.iter().any(|n| n["data"]["id"] == "a")); // reached through the edge
    assert!(nodes.iter().any(|n| n["data"]["root"] == true));
    assert_eq!(hood["elements"]["edges"][0]["data"]["relation"], "runs on");

    // bidirectional default: clicking target node `a` follows one-way edge back to `b`
    let (s, back) = get(app.clone(), "/api/node/a/neighborhood?ns=t&hops=1").await;
    assert_eq!(s, StatusCode::OK);
    let bnodes = back["elements"]["nodes"].as_array().unwrap();
    assert!(bnodes.iter().any(|n| n["data"]["id"] == "b"));
    assert_eq!(back["elements"]["edges"].as_array().unwrap().len(), 1);

    // whole-graph overview loads nodes + edges + hubs without needing a search first
    let (s, ov) = get(app.clone(), "/api/graph/overview?ns=t").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(ov["node_count"], 2);
    assert_eq!(ov["edge_count"], 1);
    assert!(!ov["hubs"].as_array().unwrap().is_empty());

    let (s, rels) = get(app.clone(), "/api/relations?ns=t").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(rels["relations"][0]["label"], "runs on");

    let (s, stats) = get(app.clone(), "/api/stats?ns=t").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(stats["nodes_by_kind"]["entity"], 2);
    assert_eq!(stats["edges_by_status"]["confirmed"], 1);

    // missing node → 404
    let (s, _) = get(app.clone(), "/api/node/nope?ns=t").await;
    assert_eq!(s, StatusCode::NOT_FOUND);

    // hybrid without embedder → 400 with a clear message
    let (s, err) = get(app, "/api/search?q=x&ns=t&mode=hybrid").await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(err["error"].as_str().unwrap().contains("embedder"));
}

#[tokio::test]
async fn token_required_when_configured() {
    let c = fixture().await;
    let app = epistia_view::router(c, epistia_view::Options { token: Some("secret".into()), ..Default::default() });

    let resp = app.clone().oneshot(Request::builder().uri("/api/store").body(Body::empty()).unwrap()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    let resp = app.clone().oneshot(
        Request::builder().uri("/api/store").header("Authorization", "Bearer secret").body(Body::empty()).unwrap(),
    ).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // SPA first load via ?token=
    let resp = app.oneshot(Request::builder().uri("/?token=secret").body(Body::empty()).unwrap()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn spa_fallback_serves_index() {
    let c = fixture().await;
    let app = epistia_view::router(c, epistia_view::Options::read_only());
    let resp = app.clone().oneshot(Request::builder().uri("/").body(Body::empty()).unwrap()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let ct = resp.headers().get("content-type").unwrap().to_str().unwrap();
    assert!(ct.starts_with("text/html"));
    // unknown path → SPA fallback (client-side single page)
    let resp = app.oneshot(Request::builder().uri("/some/deep/path").body(Body::empty()).unwrap()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn overview_connected_first_prevents_fake_floating_islands() {
    let c = Epistia::builder().sqlite(":memory:").namespace("t").build().await.unwrap();
    let r = c.add_node(Node::new("relation", "uses", "uses").id("r")).await.unwrap();
    // Component 1: hub A (deg=9) connected to a1..a9 (deg=1) -> 10 nodes
    let a = c.add_node(Node::new("topic", "HubA", "A").id("a")).await.unwrap();
    for i in 1..=9 {
        let leaf = c.add_node(Node::new("topic", format!("LeafA{i}"), "leaf").id(format!("a{i}"))).await.unwrap();
        c.add_edge(Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&a, &r, &leaf) }).await.unwrap();
    }
    // Component 2: hub B (deg=5) connected to b1..b5 (deg=1) -> 6 nodes (total 16)
    let b = c.add_node(Node::new("topic", "HubB", "B").id("b")).await.unwrap();
    for i in 1..=5 {
        let leaf = c.add_node(Node::new("topic", format!("LeafB{i}"), "leaf").id(format!("b{i}"))).await.unwrap();
        c.add_edge(Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&b, &r, &leaf) }).await.unwrap();
    }
    let app = epistia_view::router(Arc::new(c), epistia_view::Options::read_only());

    // With limit=11 (10 nodes in Component 1 + 1 leftover slot):
    // Old degree-only SQL picked [HubA, HubB, LeafA1..9], leaving HubB as a fake floating island!
    // Connected-first expands Component 1 completely and refuses to insert lone HubB with 0 visible neighbors.
    let (s, ov) = get(app, "/api/graph/overview?ns=t&limit=11").await;
    assert_eq!(s, StatusCode::OK);
    let nodes = ov["elements"]["nodes"].as_array().unwrap();
    let edges = ov["elements"]["edges"].as_array().unwrap();
    assert_eq!(nodes.len(), 10);
    for n in nodes {
        let nid = n["data"]["id"].as_str().unwrap();
        let visible_deg = edges
            .iter()
            .filter(|e| e["data"]["source"] == nid || e["data"]["target"] == nid)
            .count();
        assert!(visible_deg >= 1, "connected node {nid} must not appear as a fake floating island in overview");
    }
}

#[tokio::test]
async fn bitemporal_as_of_and_profile_metadata() {
    let c = Epistia::builder().sqlite(":memory:").namespace("t").build().await.unwrap();
    let a = c.add_node(Node::new("entity", "ModelA", "A").id("a")).await.unwrap();
    let b = c.add_node(Node::new("entity", "Bench2024", "old bench").id("b")).await.unwrap();
    let d = c.add_node(Node::new("entity", "Bench2025", "new bench").id("d")).await.unwrap();
    let r = c.add_node(Node::new("relation", "evaluated_on", "evaluated on").id("r")).await.unwrap();

    c.add_edge(Edge {
        id: Some("e_old".into()),
        status: EdgeStatus::Confirmed,
        valid_from: Some("2024-01-01".into()),
        valid_until: Some("2025-01-01".into()),
        ..Edge::proposed(&a, &r, &b)
    })
    .await
    .unwrap();
    c.add_edge(Edge {
        id: Some("e_new".into()),
        status: EdgeStatus::Confirmed,
        valid_from: Some("2025-01-01".into()),
        valid_until: None,
        ..Edge::proposed(&a, &r, &d)
    })
    .await
    .unwrap();

    let app = epistia_view::router(Arc::new(c), epistia_view::Options::read_only());

    // Store info exposes profile & margin metadata
    let (s, store) = get(app.clone(), "/api/store").await;
    assert_eq!(s, StatusCode::OK);
    assert!(store["default_margin"].is_number());
    assert!(store["available_profiles"].is_array());

    // Node detail exposes valid_from / valid_until
    let (s, detail) = get(app.clone(), "/api/node/a?ns=t").await;
    assert_eq!(s, StatusCode::OK);
    let edges = detail["edges"].as_array().unwrap();
    assert!(edges.iter().any(|e| e["id"] == "e_old" && e["valid_until"].as_str().unwrap().starts_with("2025-01-01")));

    // Snapshot in mid-2024 sees only e_old
    let (s, ov24) = get(app.clone(), "/api/graph/overview?ns=t&as_of=2024-06-15").await;
    assert_eq!(s, StatusCode::OK);
    let e24 = ov24["elements"]["edges"].as_array().unwrap();
    assert_eq!(e24.len(), 1);
    assert_eq!(e24[0]["data"]["id"], "e_old");

    // Snapshot in mid-2025 sees only e_new
    let (s, hood25) = get(app.clone(), "/api/node/a/neighborhood?ns=t&as_of=2025-06-15").await;
    assert_eq!(s, StatusCode::OK);
    let h25 = hood25["elements"]["edges"].as_array().unwrap();
    assert_eq!(h25.len(), 1);
    assert_eq!(h25[0]["data"]["id"], "e_new");

    // Invalid timestamp -> 400 Bad Request
    let (s, _) = get(app, "/api/graph/overview?ns=t&as_of=not-a-date").await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn layers_api_filters_overview_neighborhood_and_search() {
    let c = Epistia::builder().sqlite(":memory:").namespace("t").build().await.unwrap();
    let base_n = c
        .add_node(Node::new("entity", "SourceDoc", "Alpha rule document").id("n_base"))
        .await
        .unwrap();
    let ov_n = c
        .add_node(
            Node::new("concept", "AlphaConcept", "Derived alpha concept")
                .id("n_ov")
                .layer("concepts"),
        )
        .await
        .unwrap();
    let rel = c
        .add_node(Node::new("relation", "derived_from", "derived from").id("r"))
        .await
        .unwrap();
    c.add_edge(Edge {
        id: Some("e_cross".into()),
        status: EdgeStatus::Confirmed,
        ..Edge::proposed(&ov_n, &rel, &base_n).layer("concepts")
    })
    .await
    .unwrap();

    let app = epistia_view::router(Arc::new(c), epistia_view::Options::read_only());

    let (s, layers_res) = get(app.clone(), "/api/layers?ns=t").await;
    assert_eq!(s, StatusCode::OK);
    let ls = layers_res["layers"].as_array().unwrap();
    assert_eq!(ls.len(), 2);
    assert_eq!(ls[0]["name"], "base");
    assert_eq!(ls[1]["name"], "concepts");

    // Overview without filter sees both nodes and the cross-layer edge
    let (s, ov_all) = get(app.clone(), "/api/graph/overview?ns=t").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(ov_all["elements"]["nodes"].as_array().unwrap().len(), 2);
    assert_eq!(ov_all["elements"]["edges"].as_array().unwrap().len(), 1);

    // Overview filtered to base only hides concepts node & edge
    let (s, ov_base) = get(app.clone(), "/api/graph/overview?ns=t&layers=base").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(ov_base["elements"]["nodes"].as_array().unwrap().len(), 1);
    assert_eq!(ov_base["elements"]["nodes"][0]["data"]["id"], "n_base");
    assert_eq!(ov_base["elements"]["edges"].as_array().unwrap().len(), 0);

    // Search filtered to concepts returns only AlphaConcept
    let (s, sr) = get(app.clone(), "/api/search?ns=t&q=alpha&mode=text&layers=concepts").await;
    assert_eq!(s, StatusCode::OK);
    let hits = sr["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["id"], "n_ov");

    // Neighborhood of n_base filtered to base excludes n_ov; with base,concepts includes it
    let (s, h_base) = get(app.clone(), "/api/node/n_base/neighborhood?ns=t&layers=base").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h_base["elements"]["nodes"].as_array().unwrap().len(), 1);
    let (s, h_both) =
        get(app, "/api/node/n_base/neighborhood?ns=t&layers=base,concepts").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h_both["elements"]["nodes"].as_array().unwrap().len(), 2);
    assert_eq!(h_both["elements"]["edges"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn node_detail_returns_structured_props() {
    let c = Epistia::builder().sqlite(":memory:").namespace("t").build().await.unwrap();
    let props = serde_json::json!({
        "bwb_id": "BWBR0005537",
        "review_status": "confirmed",
        "archived": false,
        "rows": [{"min": 0, "rate": 0.15}]
    });
    c.add_node(
        Node::new("article", "Artikel 1", "Schone letterlijke wettekst.")
            .id("art1")
            .props(props.clone()),
    )
    .await
    .unwrap();

    let app = epistia_view::router(Arc::new(c), epistia_view::Options::read_only());
    let (s, detail) = get(app, "/api/node/art1?ns=t").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(detail["node"]["body"], "Schone letterlijke wettekst.");
    assert_eq!(detail["node"]["props"], props);
}

#[tokio::test]
async fn studio_excludes_soft_deleted_nodes_and_app_state() {
    let c = Epistia::builder().sqlite(":memory:").namespace("t").build().await.unwrap();
    c.add_node(Node::new("article", "Active Art", "Visible article").id("art_ok"))
        .await
        .unwrap();
    c.add_node(Node::new("article", "Deleted Art", "Hidden XYZZY_DEL_VIEW").id("art_del"))
        .await
        .unwrap();
    assert!(c.soft_delete_node("art_del").await.unwrap());

    let app_handle = c.app().unwrap();
    app_handle
        .put_document(
            epistia::app::AppDocumentInput::new("brief", "b1")
                .title("XYZZY_APP_VIEW")
                .body_text("XYZZY_APP_VIEW"),
        )
        .await
        .unwrap();
    app_handle
        .append_message("chat", "user", "XYZZY_APP_VIEW msg", serde_json::json!({}))
        .await
        .unwrap();

    let app = epistia_view::router(Arc::new(c), epistia_view::Options::read_only());

    // Direct detail lookup on soft-deleted node returns 404/error
    let (s_del, _) = get(app.clone(), "/api/node/art_del?ns=t").await;
    assert_ne!(s_del, StatusCode::OK);

    // Overview, stats, and search exclude soft-deleted nodes and app tables
    let (s_ov, ov) = get(app.clone(), "/api/graph/overview?ns=t").await;
    assert_eq!(s_ov, StatusCode::OK);
    let nodes = ov["elements"]["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), 1);
    assert_eq!(nodes[0]["data"]["id"], "art_ok");

    let (s_st, stats) = get(app.clone(), "/api/stats?ns=t").await;
    assert_eq!(s_st, StatusCode::OK);
    assert_eq!(stats["nodes_by_kind"]["article"], 1);

    let (s_q1, q1) = get(app.clone(), "/api/search?ns=t&q=XYZZY_DEL_VIEW&mode=text").await;
    assert_eq!(s_q1, StatusCode::OK);
    assert!(q1["hits"].as_array().unwrap().is_empty());

    let (s_q2, q2) = get(app, "/api/search?ns=t&q=XYZZY_APP_VIEW&mode=text").await;
    assert_eq!(s_q2, StatusCode::OK);
    assert!(q2["hits"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn app_state_and_trash_read_endpoints() {
    let c = Epistia::builder().sqlite(":memory:").namespace("t").build().await.unwrap();
    let n_active = c
        .add_node(Node::new("concept", "Active Concept", "Visible node").slug("active-slug"))
        .await
        .unwrap();
    let n_del = c
        .add_node(
            Node::new("concept", "Deleted Concept", "Archived body")
                .slug("deleted-slug")
                .props(serde_json::json!({ "status": "retired" })),
        )
        .await
        .unwrap();
    let before = c.app().unwrap().capture_graph_bundle(std::slice::from_ref(&n_del), &[]).await.unwrap();
    assert!(c.soft_delete_node(&n_del).await.unwrap());
    let after = c.app().unwrap().capture_graph_bundle(std::slice::from_ref(&n_del), &[]).await.unwrap();

    let app_handle = c.app().unwrap();
    app_handle
        .put_document(
            epistia::app::AppDocumentInput::new("brief", "current")
                .title("Project Brief")
                .body_text("Inspectable app document")
                .data_json(serde_json::json!({ "version": 2 })),
        )
        .await
        .unwrap();
    app_handle
        .put_document(
            epistia::app::AppDocumentInput::new("settings", "prefs")
                .title("Preferences")
                .data_json(serde_json::json!({ "theme": "dark" })),
        )
        .await
        .unwrap();
    app_handle
        .append_message("step:1/brief", "user", "Hello Epistia", serde_json::json!({ "focus": "intro" }))
        .await
        .unwrap();
    app_handle
        .append_message("step:1/brief", "assistant", "Hi there!", serde_json::json!({ "citations": [n_active] }))
        .await
        .unwrap();
    app_handle
        .record_audit_event(epistia::app::NewAuditEvent {
            scope: "step-1".into(),
            actor: "alice".into(),
            origin: "manual".into(),
            action: "concept.delete".into(),
            summary: "Deleted Concept moved to trash".into(),
            target_ids: vec![n_del.clone()],
            meta_json: serde_json::json!({ "reason": "duplicate" }),
            before,
            after,
            undoable: true,
            linked_event_id: None,
        })
        .await
        .unwrap();

    let router = epistia_view::router(Arc::new(c), epistia_view::Options::read_only());

    // 1. Overview
    let (s, ov) = get(router.clone(), "/api/app/overview?ns=t").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(ov["total_documents"], 2);
    assert_eq!(ov["document_kinds"].as_array().unwrap().len(), 2);
    assert_eq!(ov["threads"].as_array().unwrap().len(), 1);
    assert_eq!(ov["total_messages"], 2);
    assert_eq!(ov["audit_summary"]["total_events"], 1);
    assert_eq!(ov["audit_summary"]["can_undo"], true);
    assert_eq!(ov["deleted_count"], 1);

    // 2. Documents
    let (s, docs) = get(router.clone(), "/api/app/documents?ns=t&kind=brief").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(docs["documents"].as_array().unwrap().len(), 1);
    assert_eq!(docs["documents"][0]["title"], "Project Brief");
    assert_eq!(docs["documents"][0]["data_json"]["version"], 2);

    // 3. Messages (with slash & colon in thread_key safely via query param)
    let (s, msgs) = get(router.clone(), "/api/app/messages?ns=t&thread_key=step%3A1%2Fbrief").await;
    assert_eq!(s, StatusCode::OK);
    let mlist = msgs["messages"].as_array().unwrap();
    assert_eq!(mlist.len(), 2);
    assert_eq!(mlist[0]["seq"], 1);
    assert_eq!(mlist[1]["role"], "assistant");

    // 4. Audit & Markdown export
    let (s, audit) = get(router.clone(), "/api/app/audit?ns=t&scope=step-1&origin=manual").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(audit["events"].as_array().unwrap().len(), 1);
    assert_eq!(audit["events"][0]["action"], "concept.delete");

    let (s, md) = get(router.clone(), "/api/app/audit/markdown?ns=t&scope=step-1").await;
    assert_eq!(s, StatusCode::OK);
    assert!(md["markdown"].as_str().unwrap().contains("Deleted Concept moved to trash"));

    // 5. Soft-deleted nodes (Trash)
    let (s, del) = get(router, "/api/app/deleted?ns=t").await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(del["total"], 1);
    assert_eq!(del["nodes"].as_array().unwrap().len(), 1);
    assert_eq!(del["nodes"][0]["id"], n_del);
    assert_eq!(del["nodes"][0]["slug"], "deleted-slug");
    assert_eq!(del["nodes"][0]["props"]["status"], "retired");
}

#[tokio::test]
async fn studio_ask_surfaces_deferred_candidates_and_guards_materialize_in_readonly_mode() {
    let c = Epistia::builder().sqlite(":memory:").namespace("t").build().await.unwrap();
    let deferred_id = c
        .add_node(
            Node::new("article", "Camper Conversion Rules", "Special camper tariff provisions.")
                .props(serde_json::json!({
                    "materialization_state": "deferred",
                    "triage_tier": "deferred",
                    "triage_p": 0.55,
                    "triage_reason": "Borderline relevance"
                })),
        )
        .await
        .unwrap();

    // Read-only router (default)
    let router = epistia_view::router(Arc::new(c), epistia_view::Options::default());

    // 1. /api/ask with mode='evidence_pack' + surface_unmaterialized=true succeeds read-only and reports candidate
    let (status, ask_out) = post_json(
        router.clone(),
        "/api/ask",
        serde_json::json!({
            "ns": "t",
            "question": "camper tariff",
            "mode": "evidence_pack",
            "surface_unmaterialized": true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let cands = ask_out["unmaterialized_candidates"].as_array().unwrap();
    assert_eq!(cands.len(), 1);
    assert_eq!(cands[0]["node_id"], deferred_id);

    // 2. /api/ask with auto_materialize=true is rejected (403) in read-only mode
    let (status_auto, _) = post_json(
        router.clone(),
        "/api/ask",
        serde_json::json!({
            "ns": "t",
            "question": "camper tariff",
            "mode": "evidence_pack",
            "auto_materialize": true
        }),
    )
    .await;
    assert_eq!(status_auto, StatusCode::FORBIDDEN);

    // 3. /api/materialize is rejected (403) in read-only mode
    let (status_mat, _) = post_json(
        router,
        "/api/materialize",
        serde_json::json!({
            "ns": "t",
            "node_ids": [deferred_id]
        }),
    )
    .await;
    assert_eq!(status_mat, StatusCode::FORBIDDEN);
}
