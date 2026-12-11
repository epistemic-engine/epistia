//! Epistia View — a human-facing inspector for any Epistia graph (V1).
//!
//! **Embeddable building block (VD7):** mount the router in a host project
//! in ~2 lines; the host keeps ownership of the process and the `Epistia`
//! instance, and View inherits its providers (including the db sidecar, D46):
//!
//! ```no_run
//! # async fn example() -> epistia::Result<()> {
//! let epistia = std::sync::Arc::new(epistia::Epistia::configured().await?);
//! let view = epistia_view::router(epistia, epistia_view::Options::read_only());
//! // app = app.nest("/graph", view);   // in the host's axum router
//! # Ok(()) }
//! ```
//!
//! **Standalone:** `epistia-view ./graph.db [--bind 0.0.0.0] [--port 8090]
//! [--token …]`. Headless-first security (VD8): non-localhost binds require
//! a token (`--token` or `EPISTIA_VIEW_TOKEN`); the SPA accepts `?token=…`
//! on first load and then sends `Authorization: Bearer`.
//!
//! V1 is **read-only** (VD3): browse, search, neighborhood graph, node
//! detail, vocabulary, stats. Debug actions arrive in V3.

pub mod api;
pub mod config_api;
pub mod demo;
pub mod ingest;
pub mod service;
pub mod studio;

use std::sync::Arc;

use axum::extract::Request;
use axum::http::{header, StatusCode, Uri};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;
use epistia::Epistia;
use include_dir::{include_dir, Dir};

/// Frontend build output (Svelte + Vite + Cytoscape.js), embedded so the
/// crate ships as one binary. Rebuild: `cd frontend && npm run build`.
static ASSETS: Dir<'_> = include_dir!("$CARGO_MANIFEST_DIR/frontend/dist");

#[derive(Clone, Default)]
pub struct Options {
    /// Bearer token required on every request when set (VD8).
    pub token: Option<String>,
    /// V3 debug actions (review decisions, entail selection, recanonicalize,
    /// unmerge, ingest, create new graph). Off by default (VD3); all writes go
    /// through the core API.
    pub allow_debug: bool,
    /// Core db path (for reading the manage overlay report and sidecar config).
    pub core_path: Option<std::path::PathBuf>,
    /// Optional workspace directory containing `.db` graphs for multi-DB switching
    /// and creating new graphs. Defaults to `core_path.parent()` when `core_path` is set.
    pub db_dir: Option<std::path::PathBuf>,
}

impl Options {
    /// V1/V2 default: read-only; debug actions arrive with `allow_debug`.
    pub fn read_only() -> Self {
        Self::default()
    }
}

/// The mountable router: JSON API + embedded SPA with fallback.
pub fn router(epistia: Arc<Epistia>, opts: Options) -> Router {
    let resolved_db_dir = opts.db_dir.clone().or_else(|| {
        opts.core_path
            .as_deref()
            .and_then(|p| p.parent())
            .filter(|p| !p.as_os_str().is_empty())
            .map(std::path::Path::to_path_buf)
    });
    let state = api::AppState {
        epistia: Arc::new(std::sync::RwLock::new(epistia)),
        token: opts.token.clone(),
        allow_debug: opts.allow_debug,
        core_path: Arc::new(std::sync::RwLock::new(opts.core_path.clone())),
        db_dir: resolved_db_dir,
        ingest: ingest::IngestManager::new(),
    };
    Router::new()
        .merge(api::routes().with_state(state))
        .fallback(get(asset))
        .layer(middleware::from_fn_with_state(opts.token, auth))
}

/// VD8 auth: Bearer header or `?token=` query (the SPA's first load).
async fn auth(
    axum::extract::State(token): axum::extract::State<Option<String>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(expected) = token else { return next.run(req).await };
    let header_ok = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.strip_prefix("Bearer ").unwrap_or("") == expected)
        .unwrap_or(false);
    let query_ok = req
        .uri()
        .query()
        .map(|q| {
            q.split('&').any(|kv| {
                let mut it = kv.splitn(2, '=');
                it.next() == Some("token") && it.next() == Some(expected.as_str())
            })
        })
        .unwrap_or(false);
    if header_ok || query_ok {
        next.run(req).await
    } else {
        (StatusCode::UNAUTHORIZED, "token required (Authorization: Bearer … or ?token=…)").into_response()
    }
}

/// Static assets + SPA fallback. Paths are relative to the mount point,
/// so nesting under `/graph` works (axum strips the prefix).
async fn asset(uri: Uri) -> Response {
    let path = uri.path().trim_start_matches('/');
    let path = if path.is_empty() { "index.html" } else { path };
    match ASSETS.get_file(path) {
        Some(f) => {
            let ct = content_type(path);
            ([(header::CONTENT_TYPE, ct)], f.contents()).into_response()
        }
        None => match ASSETS.get_file("index.html") {
            Some(f) => ([(header::CONTENT_TYPE, "text/html; charset=utf-8")], f.contents()).into_response(),
            None => (StatusCode::NOT_FOUND, "frontend assets missing").into_response(),
        },
    }
}

fn content_type(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" | "map" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "txt" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}
