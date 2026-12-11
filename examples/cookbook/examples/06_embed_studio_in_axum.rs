//! Example 06 — Mounting Epistia Studio + REST API inside Your Own Axum Web App (`epistia-view`)
//!
//! Run from the repository root:
//! ```bash
//! cargo run --example 06_embed_studio_in_axum
//! ```
//!
//! What this demonstrates (100% offline, exits immediately via in-process `oneshot` requests):
//! 1. Nesting the full **Epistia Studio SPA + JSON REST API** (`epistia_view::router`)
//!    inside your own `axum::Router` under `/graph` in ~5 lines of code.
//! 2. Protecting the embedded graph endpoints with a Bearer token (`Options { token, .. }`)
//!    while keeping your host app's `/health` route open.
//! 3. Calling the live mounted API (`/health`, `/graph/api/stats`, `/graph/api/node/{id}`)
//!    in-process so you can verify auth enforcement and JSON payloads cleanly.
//!
//! To serve on a real TCP socket in your application:
//! ```ignore
//! let listener = tokio::net::TcpListener::bind("127.0.0.1:8080").await?;
//! axum::serve(listener, app).await?;
//! // Open http://127.0.0.1:8080/graph/?token=dev-secret-token in your browser!
//! ```

use std::sync::Arc;

use axum::{
    body::{to_bytes, Body},
    http::{header, Request, StatusCode},
    routing::get,
    Json, Router,
};
use epistia::{Edge, EdgeStatus, Epistia, Node};
use epistia_view::Options;
use serde_json::{json, Value};
use tower::ServiceExt;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Open Epistia (SQLite in-memory here; swap `.sqlite("./app.db")` or `.postgres(dsn)` in prod)
    let epistia = Arc::new(
        Epistia::builder()
            .sqlite(":memory:")
            .namespace("demo")
            .build()
            .await?,
    );

    let api = epistia
        .add_node(Node::new("service", "Order Service", "Handles checkout lifecycle.").slug("svc-orders"))
        .await?;
    let db = epistia
        .add_node(Node::new("datastore", "PostgreSQL 17", "Primary relational store.").slug("db-pg"))
        .await?;
    let rel = epistia
        .add_node(Node::new("relation", "backed_by", "Service persists data in datastore."))
        .await?;
    let mut e = Edge::proposed(&api, &rel, &db);
    e.status = EdgeStatus::Confirmed;
    epistia.add_edge(e).await?;

    // 2. Mount Epistia Studio + REST API inside your own Axum router under `/graph`
    let studio = epistia_view::router(
        epistia.clone(),
        Options {
            token: Some("dev-secret-token".into()),
            allow_debug: false, // read-only inspector; flip to true for interactive review/settings
            ..Options::read_only()
        },
    );

    let app = Router::new()
        .route("/health", get(|| async { Json(json!({ "ok": true, "app": "my-host-service" })) }))
        .nest("/graph", studio);

    // 3. Verify host route works without token
    let res = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty())?)
        .await?;
    assert_eq!(res.status(), StatusCode::OK);
    println!("[1] Host route GET /health -> {}", res.status());

    // 4. Verify `/graph/api/stats` rejects missing Bearer token (401 Unauthorized)
    let unauth = app
        .clone()
        .oneshot(Request::builder().uri("/graph/api/stats").body(Body::empty())?)
        .await?;
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);
    println!("[2] Unauthenticated GET /graph/api/stats -> {} (protected!)", unauth.status());

    // 5. Verify authenticated `/graph/api/stats` and `/graph/api/node/{id}` return live graph JSON
    let stats_res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/graph/api/stats")
                .header(header::AUTHORIZATION, "Bearer dev-secret-token")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(stats_res.status(), StatusCode::OK);
    let stats_json: Value = serde_json::from_slice(&to_bytes(stats_res.into_body(), 1_000_000).await?)?;
    println!("[3] Authenticated GET /graph/api/stats -> {}", stats_json);

    let node_res = app
        .oneshot(
            Request::builder()
                .uri(format!("/graph/api/node/{api}"))
                .header(header::AUTHORIZATION, "Bearer dev-secret-token")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(node_res.status(), StatusCode::OK);
    let node_json: Value = serde_json::from_slice(&to_bytes(node_res.into_body(), 1_000_000).await?)?;
    assert_eq!(node_json["node"]["label"], "Order Service");
    println!(
        "[4] Authenticated GET /graph/api/node/{api} -> label={:?}, edges={}",
        node_json["node"]["label"].as_str().unwrap_or(""),
        node_json["edges"].as_array().map(|a| a.len()).unwrap_or(0)
    );

    println!("OK — Example 06 completed.");
    Ok(())
}
