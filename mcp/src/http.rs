//! Streamable HTTP transport for `epistia-mcp` (MCP 2025-03-26).
//!
//! Enables a single shared `epistia-mcp` server to serve multiple IDE windows, CLI sessions,
//! and parallel subagents over `POST /mcp` (with optional SSE streaming for `notifications/progress`
//! when the client sends `Accept: text/event-stream`) plus `GET /health`.
//!
//! Security model (matching Epistia Studio VD8):
//! - Binds to `127.0.0.1` by default.
//! - Binding to any non-localhost address **requires** `--token` (or `EPISTIA_MCP_TOKEN`),
//!   validated via `Authorization: Bearer <TOKEN>`.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};

use crate::progress::{progress_notification, ProgressSink};
use crate::protocol::handle_request_with_progress;
use crate::state::McpState;

#[derive(Clone)]
pub struct HttpMcpState {
    pub mcp: Arc<McpState>,
    pub token: Option<String>,
}

/// Build an Axum router serving Streamable HTTP MCP at `/mcp` and health checks at `/health`.
pub fn router(mcp: Arc<McpState>, token: Option<String>) -> Router {
    let st = HttpMcpState { mcp, token };
    Router::new()
        .route("/health", get(health))
        .route("/mcp", post(mcp_post).delete(mcp_delete))
        .with_state(st)
}

fn is_localhost_bind(addr: &SocketAddr) -> bool {
    addr.ip().is_loopback()
}

struct BoxedResponse(Box<Response>);

impl IntoResponse for BoxedResponse {
    fn into_response(self) -> Response {
        *self.0
    }
}

fn check_auth(expected: Option<&str>, headers: &HeaderMap) -> Result<(), BoxedResponse> {
    let Some(tok) = expected.filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    let supplied = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
        .map(str::trim);
    if supplied == Some(tok) {
        Ok(())
    } else {
        Err(BoxedResponse(Box::new(
            (
                StatusCode::UNAUTHORIZED,
                Json(json!({ "error": "missing or invalid Authorization: Bearer <token>" })),
            )
                .into_response(),
        )))
    }
}

async fn health(State(st): State<HttpMcpState>) -> impl IntoResponse {
    let status = st.mcp.status().await;
    Json(json!({
        "ok": true,
        "server": "epistia-mcp",
        "version": env!("CARGO_PKG_VERSION"),
        "transport": "streamable-http",
        "active_db": status["active_db"],
        "active_namespace": status["active_namespace"],
    }))
}

async fn mcp_delete(
    State(st): State<HttpMcpState>,
    headers: HeaderMap,
) -> Result<impl IntoResponse, BoxedResponse> {
    check_auth(st.token.as_deref(), &headers)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn mcp_post(
    State(st): State<HttpMcpState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Result<Response, BoxedResponse> {
    check_auth(st.token.as_deref(), &headers)?;

    let wants_sse = headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.contains("text/event-stream"))
        .unwrap_or(false);

    // Handle JSON-RPC batch arrays or single requests.
    if let Value::Array(reqs) = payload {
        let mut responses = Vec::new();
        for r in reqs {
            if let Some(resp) = handle_request_with_progress(&st.mcp, r, None).await {
                responses.push(resp);
            }
        }
        if responses.is_empty() {
            return Ok(StatusCode::ACCEPTED.into_response());
        }
        return Ok(Json(Value::Array(responses)).into_response());
    }

    // Single JSON-RPC request: collect optional progress notifications if client accepts SSE
    // and provided `_meta.progressToken`.
    let progress_token = payload
        .pointer("/params/_meta/progressToken")
        .cloned()
        .filter(|v| !v.is_null());

    let buffered_notes: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let sink: Option<ProgressSink> = if wants_sse {
        progress_token.as_ref().map(|tok| {
            let tok_c = tok.clone();
            let buf = buffered_notes.clone();
            Arc::new(move |prog: f64, total: Option<f64>, msg: String| {
                if let Ok(mut guard) = buf.lock() {
                    guard.push(progress_notification(&tok_c, prog, total, &msg));
                }
            }) as ProgressSink
        })
    } else {
        None
    };

    let response = handle_request_with_progress(&st.mcp, payload, sink).await;
    let Some(resp) = response else {
        return Ok(StatusCode::ACCEPTED.into_response());
    };

    if wants_sse {
        let mut sse_body = String::new();
        if let Ok(notes) = buffered_notes.lock() {
            for note in notes.iter() {
                if let Ok(s) = serde_json::to_string(note) {
                    sse_body.push_str("event: message\ndata: ");
                    sse_body.push_str(&s);
                    sse_body.push_str("\n\n");
                }
            }
        }
        let encoded = serde_json::to_string(&resp).unwrap_or_else(|_| resp.to_string());
        sse_body.push_str("event: message\ndata: ");
        sse_body.push_str(&encoded);
        sse_body.push_str("\n\n");
        return Ok((
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")],
            sse_body,
        )
            .into_response());
    }

    Ok(Json(resp).into_response())
}

/// Bind and serve `epistia-mcp` over Streamable HTTP until Ctrl-C.
pub async fn serve_http(
    mcp: Arc<McpState>,
    bind: &str,
    token: Option<String>,
) -> Result<(), String> {
    let addr: SocketAddr = bind
        .parse()
        .map_err(|e| format!("invalid --http bind address '{bind}' (expected host:port, e.g. 127.0.0.1:8091): {e}"))?;
    if !is_localhost_bind(&addr) && token.as_deref().map(str::trim).unwrap_or("").is_empty() {
        return Err(format!(
            "refusing to bind epistia-mcp --http to non-localhost '{addr}' without --token or EPISTIA_MCP_TOKEN"
        ));
    }

    let app = router(mcp, token);
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| format!("failed to bind {addr}: {e}"))?;
    eprintln!("epistia-mcp Streamable HTTP listening on http://{addr}/mcp (health: /health)");
    axum::serve(listener, app)
        .await
        .map_err(|e| format!("http server error: {e}"))
}
