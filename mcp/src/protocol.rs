//! MCP JSON-RPC 2.0 protocol transport (`2025-03-26` / `2024-11-05`).
//!
//! Newline-delimited JSON on stdin/stdout (and shared dispatch for Streamable HTTP).
//! Logs MUST go to stderr only so stdout remains strictly valid JSON-RPC frames.

use std::sync::Arc;

use serde_json::{json, Value};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;

use crate::guide;
use crate::progress::{progress_notification, ProgressSink};
use crate::prompts;
use crate::state::McpState;
use crate::tools;

const SUPPORTED_VERSIONS: &[&str] = &["2025-03-26", "2024-11-05"];
const DEFAULT_VERSION: &str = "2025-03-26";

fn ok_response(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn err_response(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into(),
        }
    })
}

/// Dispatch a single parsed JSON-RPC 2.0 request/notification (backwards-compatible wrapper).
pub async fn handle_request(state: &McpState, req: Value) -> Option<Value> {
    handle_request_with_progress(state, req, None).await
}

/// Dispatch a single parsed JSON-RPC 2.0 request/notification with an optional
/// [`ProgressSink`] for emitting MCP `notifications/progress` updates.
pub async fn handle_request_with_progress(
    state: &McpState,
    req: Value,
    progress: Option<ProgressSink>,
) -> Option<Value> {
    let Some(obj) = req.as_object() else {
        return Some(err_response(
            Value::Null,
            -32600,
            "Invalid Request: expected JSON object",
        ));
    };

    let id = obj.get("id").cloned();
    let method = match obj.get("method").and_then(Value::as_str) {
        Some(m) => m,
        None => {
            return id.map(|id| err_response(id, -32600, "Invalid Request: missing method"));
        }
    };
    let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));

    // Notifications carry no `id` and must not elicit a response.
    id.as_ref()?;
    let id = id.unwrap();

    match method {
        "initialize" => {
            let requested = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or(DEFAULT_VERSION);
            let negotiated = if SUPPORTED_VERSIONS.contains(&requested) {
                requested
            } else {
                DEFAULT_VERSION
            };
            Some(ok_response(
                id,
                json!({
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": { "listChanged": false },
                        "resources": { "subscribe": false, "listChanged": false },
                        "prompts": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "epistia-mcp",
                        "version": env!("CARGO_PKG_VERSION"),
                    },
                    "instructions": guide::SERVER_INSTRUCTIONS,
                }),
            ))
        }
        "ping" | "notifications/initialized" | "initialized" => Some(ok_response(id, json!({}))),
        "resources/list" => Some(ok_response(
            id,
            json!({
                "resources": guide::resource_definitions(),
            }),
        )),
        "resources/templates/list" => Some(ok_response(
            id,
            json!({
                "resourceTemplates": [],
            }),
        )),
        "resources/read" => {
            let Some(uri) = params.get("uri").and_then(Value::as_str) else {
                return Some(err_response(
                    id,
                    -32602,
                    "Invalid params: missing resource `uri`",
                ));
            };
            match guide::read_resource(state, uri).await {
                Ok(contents) => Some(ok_response(id, json!({ "contents": contents }))),
                Err(msg) => Some(err_response(id, -32002, msg)),
            }
        }
        "tools/list" => Some(ok_response(
            id,
            json!({
                "tools": tools::tool_definitions(),
            }),
        )),
        "prompts/list" => Some(ok_response(
            id,
            json!({
                "prompts": prompts::prompt_definitions(),
            }),
        )),
        "prompts/get" => {
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return Some(err_response(
                    id,
                    -32602,
                    "Invalid params: missing prompt `name`",
                ));
            };
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match prompts::get_prompt(name, &args) {
                Ok(res) => Some(ok_response(id, res)),
                Err(msg) => Some(err_response(id, -32602, msg)),
            }
        }
        "tools/call" => {
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return Some(err_response(
                    id,
                    -32602,
                    "Invalid params: missing tool `name`",
                ));
            };
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match tools::call_tool_with_progress(state, name, args, progress).await {
                Ok(val) => {
                    let text =
                        serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
                    Some(ok_response(
                        id,
                        json!({
                            "content": [{ "type": "text", "text": text }],
                            "structuredContent": val,
                            "isError": false,
                        }),
                    ))
                }
                Err(msg) => Some(ok_response(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": msg }],
                        "isError": true,
                    }),
                )),
            }
        }
        other => Some(err_response(
            id,
            -32601,
            format!("Method not found: {other}"),
        )),
    }
}

/// Serve newline-delimited JSON-RPC over arbitrary async reader/writer streams,
/// emitting live `notifications/progress` frames whenever a client sends `_meta.progressToken`.
pub async fn serve_streams<R, W>(state: &McpState, reader: R, mut writer: W) -> std::io::Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let mut lines = reader.lines();
    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed = match serde_json::from_str::<Value>(trimmed) {
            Ok(req) => req,
            Err(e) => {
                let err = err_response(Value::Null, -32700, format!("Parse error: {e}"));
                let mut encoded = serde_json::to_string(&err)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
                encoded.push('\n');
                writer.write_all(encoded.as_bytes()).await?;
                writer.flush().await?;
                continue;
            }
        };

        let progress_token = parsed
            .pointer("/params/_meta/progressToken")
            .cloned()
            .filter(|v| !v.is_null());

        let (tx, mut rx) = mpsc::unbounded_channel::<Value>();
        let sink: Option<ProgressSink> = progress_token.map(|tok| {
            let tx_c = tx.clone();
            Arc::new(move |prog: f64, total: Option<f64>, msg: String| {
                let _ = tx_c.send(progress_notification(&tok, prog, total, &msg));
            }) as ProgressSink
        });
        drop(tx);

        let response = handle_request_with_progress(state, parsed, sink).await;

        // Flush any progress notifications produced during tool execution before the final response.
        while let Ok(note) = rx.try_recv() {
            let mut encoded = serde_json::to_string(&note)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
            encoded.push('\n');
            writer.write_all(encoded.as_bytes()).await?;
        }

        if let Some(resp) = response {
            let mut encoded = serde_json::to_string(&resp)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
            encoded.push('\n');
            writer.write_all(encoded.as_bytes()).await?;
        }
        writer.flush().await?;
    }
    Ok(())
}

/// Serve MCP over process stdin/stdout until EOF.
pub async fn serve_stdio(state: &McpState) -> std::io::Result<()> {
    let stdin = BufReader::new(tokio::io::stdin());
    let stdout = tokio::io::stdout();
    serve_streams(state, stdin, stdout).await
}
