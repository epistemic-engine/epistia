//! MCP Progress Notifications (`notifications/progress`) support for long-running tool calls.
//!
//! When an MCP client includes `_meta.progressToken` in a `tools/call` request, tools such as
//! `epistia_ingest`, `epistia_layers(build_summaries | materialize)`, and
//! `epistia_ask(auto_materialize: true)` emit standard JSON-RPC 2.0 `notifications/progress`
//! frames over stdio or Streamable HTTP SSE so clients show live progress without timing out.

use std::sync::Arc;

use serde_json::{json, Value};

/// Thread-safe callback emitting progress `(progress, total, message)`.
pub type ProgressSink = Arc<dyn Fn(f64, Option<f64>, String) + Send + Sync>;

/// Helper to emit a progress update if a sink is attached.
pub fn report_progress(
    sink: Option<&ProgressSink>,
    progress: f64,
    total: Option<f64>,
    message: impl Into<String>,
) {
    if let Some(cb) = sink {
        cb(progress, total, message.into());
    }
}

/// Format a standard MCP `notifications/progress` JSON-RPC 2.0 notification.
pub fn progress_notification(
    token: &Value,
    progress: f64,
    total: Option<f64>,
    message: &str,
) -> Value {
    let mut params = serde_json::Map::new();
    params.insert("progressToken".into(), token.clone());
    params.insert("progress".into(), json!(progress));
    if let Some(t) = total {
        params.insert("total".into(), json!(t));
    }
    if !message.is_empty() {
        params.insert("message".into(), json!(message));
    }
    json!({
        "jsonrpc": "2.0",
        "method": "notifications/progress",
        "params": Value::Object(params),
    })
}
