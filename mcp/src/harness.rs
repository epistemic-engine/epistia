//! Modern agent-harness MCP capabilities for `epistia-mcp`:
//! - [`tool_briefing`]: zero-LLM (<50 ms) token-budgeted session bootstrap (relevant decisions,
//!   traps, open contradictions, matching deferred sources, latest session handoff, undo status).
//! - [`tool_state`]: exposes Schema v9 `epistia::app` (isolated handoffs, scratchpad documents,
//!   audit log, atomic Undo/Redo, and soft-delete Trash) with zero knowledge-graph pollution.
//! - [`tool_ingest`]: direct file or inline ingestion (Structure-First CSV/TSV/JSON/XML +
//!   table-safe Markdown + optional 3-tier epistemic triage) with MCP progress notifications.
//! - [`compact_tool_output`]: token-saving output compactor (`compact: true`).
//! - [`render_init_hooks`]: ready-to-paste lifecycle hooks for Claude Code, Cursor & Antigravity.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use epistia::app::{AppDocumentInput, AuditFilter};
use epistia::{NodeFilter, RecallOpts};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::progress::{report_progress, ProgressSink};
use crate::state::McpState;

fn clip_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut out = String::new();
    for (n, ch) in s.chars().enumerate() {
        if n >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

/// Strip `null` values, empty arrays/objects, and verbose internal telemetry keys when the
/// caller requests `compact: true` — typically cutting 40–60% of response context tokens.
pub fn compact_tool_output(val: Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                if matches!(k.as_str(), "telemetry" | "raw_request" | "raw_response") {
                    continue;
                }
                let cleaned = compact_tool_output(v);
                let drop_empty = match &cleaned {
                    Value::Null => true,
                    Value::Array(a) => a.is_empty(),
                    Value::Object(o) => o.is_empty(),
                    Value::String(s) => s.is_empty(),
                    _ => false,
                };
                if !drop_empty || matches!(k.as_str(), "status" | "error" | "updated" | "ok") {
                    out.insert(k, cleaned);
                }
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(
            arr.into_iter()
                .map(compact_tool_output)
                .filter(|v| !v.is_null())
                .collect(),
        ),
        other => other,
    }
}

// ── 11. epistia_briefing (0-LLM <50 ms session bootstrap) ────────────────────

#[derive(Deserialize)]
struct BriefingArgs {
    task: Option<String>,
    cwd: Option<String>,
    db: Option<String>,
    namespace: Option<String>,
    layers: Option<Vec<String>>,
    #[serde(default = "default_token_budget")]
    token_budget: usize,
    #[serde(default)]
    include_homelab: bool,
}

fn default_token_budget() -> usize {
    1500
}

pub async fn tool_briefing(state: &McpState, args: Value) -> Result<Value, String> {
    let t0 = Instant::now();
    let p: BriefingArgs = serde_json::from_value(args).map_err(|e| format!("invalid args: {e}"))?;

    // Resolve target DB automatically from `cwd` when `db` was not explicitly passed.
    let mut resolved_from_cwd: Option<Value> = None;
    let effective_db = if p.db.as_deref().map(str::trim).filter(|s| !s.is_empty()).is_some() {
        p.db.clone()
    } else if let Some(cwd) = p.cwd.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let info = state.resolve_for_cwd(cwd).await;
        let matched = info
            .get("matched_db")
            .and_then(Value::as_str)
            .map(str::to_string);
        resolved_from_cwd = Some(info);
        matched
    } else {
        None
    };

    let (db_name, _db_path, c) = state
        .resolve_context(effective_db.as_deref(), p.namespace.as_deref())
        .await?;
    let ns = c.namespace().to_string();
    let char_budget = (p.token_budget.clamp(250, 8000)) * 4;
    let mut used_chars = 0usize;

    let layers = c.list_layers().await.unwrap_or_default();
    let stats = c.store().namespace_stats(&ns).await.ok();

    // 1. Relevant knowledge via hybrid/FTS5 recall (0 LLM, 0 Judge)
    let task_q = p
        .task
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let mut relevant: Vec<Value> = Vec::new();
    let mut deferred_candidates: Vec<Value> = Vec::new();

    if let Some(q) = task_q {
        let mut ropts = if c.embedder().is_some() {
            RecallOpts::hybrid(10)
        } else {
            RecallOpts::text_only(10)
        };
        ropts = ropts.layers_opt(p.layers.clone());
        if let Ok(hits) = c.recall(q, ropts).await {
            let ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
            if let Ok(nodes) = c.store().nodes_by_ids(&ns, &ids).await {
                let by_id: std::collections::HashMap<String, epistia::Node> = nodes
                    .into_iter()
                    .filter_map(|n| n.id.clone().map(|id| (id, n)))
                    .collect();
                for h in hits {
                    if let Some(n) = by_id.get(&h.id) {
                        let mat_state = n
                            .props
                            .as_ref()
                            .and_then(|pr| pr.get("materialization_state"))
                            .and_then(Value::as_str);
                        if matches!(mat_state, Some("deferred") | Some("pending")) {
                            deferred_candidates.push(json!({
                                "node_id": h.id,
                                "label": n.label,
                                "kind": n.kind,
                                "layer": n.layer,
                                "materialization_state": mat_state,
                                "triage_reason": n.props.as_ref().and_then(|pr| pr.get("triage_reason")).and_then(Value::as_str),
                            }));
                        }
                        if mat_state == Some("out_of_scope") {
                            continue;
                        }
                        let snippet = clip_chars(&n.body, 320);
                        let est = n.label.len() + snippet.len() + 64;
                        if used_chars + est > char_budget && !relevant.is_empty() {
                            break;
                        }
                        used_chars += est;
                        let mut item = json!({
                            "id": h.id,
                            "label": n.label,
                            "kind": n.kind,
                            "layer": n.layer,
                            "body": snippet,
                        });
                        if let Some(pr) = &n.props {
                            item["props"] = pr.clone();
                        }
                        relevant.push(item);
                    }
                }
            }
        }
    } else {
        // No specific task query: surface top recent/active non-metanodes cleanly.
        let filter = NodeFilter {
            layers: p.layers.clone(),
            limit: 8,
            ..Default::default()
        };
        if let Ok(nodes) = c.query_nodes(&filter).await {
            for n in nodes {
                let snippet = clip_chars(&n.body, 260);
                let est = n.label.len() + snippet.len() + 64;
                if used_chars + est > char_budget && !relevant.is_empty() {
                    break;
                }
                used_chars += est;
                relevant.push(json!({
                    "id": n.id,
                    "label": n.label,
                    "kind": n.kind,
                    "layer": n.layer,
                    "body": snippet,
                    "props": n.props,
                }));
            }
        }
    }

    // 2. Open contradictions (always high priority for honest briefing)
    let contradictions: Vec<Value> = c
        .store()
        .open_contradictions(&ns)
        .await
        .unwrap_or_default()
        .into_iter()
        .take(5)
        .map(|cd| {
            json!({
                "id": cd.id,
                "edge_a": format!("{} -[{}]-> {}", cd.edge_a.src_label, cd.edge_a.rel_label, cd.edge_a.dst_label),
                "edge_b": format!("{} -[{}]-> {}", cd.edge_b.src_label, cd.edge_b.rel_label, cd.edge_b.dst_label),
                "judge_p": cd.judge_p,
            })
        })
        .collect();

    // 3. Latest isolated session handoff + Undo availability from epistia::app
    let (latest_handoff, audit_summary) = match c.app() {
        Ok(app) => {
            let handoff = app
                .get_document("handoff", "latest")
                .await
                .ok()
                .flatten()
                .map(|d| {
                    json!({
                        "title": d.title,
                        "summary": clip_chars(&d.body_text, 600),
                        "data": d.data_json,
                        "updated_at": d.updated_at,
                    })
                });
            let audit = app.audit_summary().await.ok().map(|a| {
                json!({
                    "total_events": a.total_events,
                    "can_undo": a.can_undo,
                    "can_redo": a.can_redo,
                })
            });
            (handoff, audit)
        }
        Err(_) => (None, None),
    };

    // 4. Optional homelab infrastructure snippet if requested & available
    let mut homelab_hits: Vec<Value> = Vec::new();
    if p.include_homelab && db_name != "homelab" {
        if let Some(q) = task_q {
            if let Ok((_, _, hl)) = state.resolve_context(Some("homelab"), None).await {
                let ropts = if hl.embedder().is_some() {
                    RecallOpts::hybrid(4)
                } else {
                    RecallOpts::text_only(4)
                };
                if let Ok(hits) = hl.recall(q, ropts).await {
                    let ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
                    if let Ok(nodes) = hl.store().nodes_by_ids(hl.namespace(), &ids).await {
                        for n in nodes.into_iter().take(4) {
                            homelab_hits.push(json!({
                                "id": n.id,
                                "label": n.label,
                                "kind": n.kind,
                                "body": clip_chars(&n.body, 220),
                            }));
                        }
                    }
                }
            }
        }
    }

    let mut out = json!({
        "db": db_name,
        "namespace": ns,
        "elapsed_ms": t0.elapsed().as_millis() as u64,
        "workspace": {
            "embedder": c.embedder().map(|e| e.model()),
            "judge": c.judge_provider().map(|j| j.model()),
            "layers": layers.iter().map(|l| json!({
                "name": l.name,
                "nodes": l.node_count,
                "edges": l.edge_count,
                "readonly": l.readonly,
            })).collect::<Vec<_>>(),
            "stats": stats.map(|s| json!({
                "nodes": s.content_nodes,
                "edges_confirmed": s.confirmed_edges,
                "edges_proposed": s.proposed_edges,
            })),
        },
        "relevant_knowledge": relevant,
        "open_contradictions": contradictions,
        "deferred_candidates": deferred_candidates,
        "latest_handoff": latest_handoff,
        "app_audit": audit_summary,
    });
    if let Some(cwd_info) = resolved_from_cwd {
        out["cwd_resolution"] = cwd_info;
    }
    if !homelab_hits.is_empty() {
        out["homelab_context"] = Value::Array(homelab_hits);
    }
    Ok(out)
}

// ── 12. epistia_state (isolated epistia::app handoffs, docs, audit, undo, trash)

#[derive(Deserialize)]
struct StateArgs {
    action: String,
    db: Option<String>,
    namespace: Option<String>,
    // Handoff / document fields
    kind: Option<String>,
    key: Option<String>,
    title: Option<String>,
    summary: Option<String>,
    body: Option<String>,
    next_steps: Option<Vec<String>>,
    open_questions: Option<Vec<String>>,
    data: Option<Value>,
    // Audit / undo / trash / history fields
    scope: Option<String>,
    actor: Option<String>,
    node_id: Option<String>,
    edge_id: Option<String>,
    #[serde(default = "default_state_limit")]
    limit: usize,
}

fn default_state_limit() -> usize {
    20
}

pub async fn tool_state(state: &McpState, args: Value) -> Result<Value, String> {
    let p: StateArgs = serde_json::from_value(args).map_err(|e| format!("invalid args: {e}"))?;
    let (db_name, _, c) = state
        .resolve_context(p.db.as_deref(), p.namespace.as_deref())
        .await?;
    let ns = c.namespace().to_string();
    let app = c.app().map_err(|e| e.to_string())?;

    match p.action.as_str() {
        "save_handoff" => {
            let summary = p
                .summary
                .as_deref()
                .or(p.body.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("epistia_state action='save_handoff' requires `summary`")?;
            let key = p
                .key
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("latest");
            let title = p
                .title
                .clone()
                .unwrap_or_else(|| format!("Session Handoff ({key})"));
            let mut payload = p.data.unwrap_or_else(|| json!({}));
            if let Some(obj) = payload.as_object_mut() {
                if let Some(steps) = p.next_steps {
                    obj.insert("next_steps".into(), json!(steps));
                }
                if let Some(qs) = p.open_questions {
                    obj.insert("open_questions".into(), json!(qs));
                }
            }
            let doc = app
                .put_document(
                    AppDocumentInput::new("handoff", key)
                        .title(title)
                        .body_text(summary)
                        .data_json(payload),
                )
                .await
                .map_err(|e| e.to_string())?;
            Ok(json!({
                "db": db_name,
                "namespace": ns,
                "saved": true,
                "handoff": doc,
            }))
        }
        "get_handoff" => {
            let key = p
                .key
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("latest");
            let doc = app
                .get_document("handoff", key)
                .await
                .map_err(|e| e.to_string())?;
            Ok(json!({
                "db": db_name,
                "namespace": ns,
                "key": key,
                "handoff": doc,
            }))
        }
        "put_doc" => {
            let kind = p
                .kind
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("epistia_state action='put_doc' requires `kind`")?;
            let key = p
                .key
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("epistia_state action='put_doc' requires `key`")?;
            let mut input = AppDocumentInput::new(kind, key);
            if let Some(t) = p.title {
                input = input.title(t);
            }
            if let Some(b) = p.body.or(p.summary) {
                input = input.body_text(b);
            }
            if let Some(d) = p.data {
                input = input.data_json(d);
            }
            let doc = app.put_document(input).await.map_err(|e| e.to_string())?;
            Ok(json!({ "db": db_name, "namespace": ns, "document": doc }))
        }
        "get_doc" => {
            let kind = p
                .kind
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("epistia_state action='get_doc' requires `kind`")?;
            let key = p
                .key
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("epistia_state action='get_doc' requires `key`")?;
            let doc = app
                .get_document(kind, key)
                .await
                .map_err(|e| e.to_string())?;
            Ok(json!({ "db": db_name, "namespace": ns, "document": doc }))
        }
        "list_docs" => {
            let kind = p.kind.as_deref().map(str::trim).unwrap_or("");
            let docs = app
                .list_documents(kind, p.limit.clamp(1, 200), 0)
                .await
                .map_err(|e| e.to_string())?;
            Ok(json!({ "db": db_name, "namespace": ns, "documents": docs }))
        }
        "delete_doc" => {
            let kind = p
                .kind
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("epistia_state action='delete_doc' requires `kind`")?;
            let key = p
                .key
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("epistia_state action='delete_doc' requires `key`")?;
            let deleted = app
                .delete_document(kind, key)
                .await
                .map_err(|e| e.to_string())?;
            Ok(json!({ "db": db_name, "namespace": ns, "deleted": deleted }))
        }
        "audit_log" => {
            let filter = AuditFilter {
                scope: p.scope,
                limit: p.limit.clamp(1, 200),
                ..Default::default()
            };
            let events = app
                .list_audit_events(&filter)
                .await
                .map_err(|e| e.to_string())?;
            let summary = app.audit_summary().await.map_err(|e| e.to_string())?;
            Ok(json!({
                "db": db_name,
                "namespace": ns,
                "summary": summary,
                "events": events,
            }))
        }
        "undo" => {
            let actor = p.actor.as_deref().unwrap_or("mcp-agent");
            let outcome = app.undo_last(actor).await.map_err(|e| e.to_string())?;
            Ok(json!({
                "db": db_name,
                "namespace": ns,
                "undone": outcome.is_some(),
                "outcome": outcome,
            }))
        }
        "redo" => {
            let actor = p.actor.as_deref().unwrap_or("mcp-agent");
            let outcome = app.redo_last(actor).await.map_err(|e| e.to_string())?;
            Ok(json!({
                "db": db_name,
                "namespace": ns,
                "redone": outcome.is_some(),
                "outcome": outcome,
            }))
        }
        "trash_list" => {
            let filter = NodeFilter {
                only_deleted: true,
                limit: p.limit.clamp(1, 200),
                ..Default::default()
            };
            let deleted = c.query_nodes(&filter).await.map_err(|e| e.to_string())?;
            Ok(json!({
                "db": db_name,
                "namespace": ns,
                "deleted_nodes": deleted,
            }))
        }
        "trash_restore" => {
            let nid = p
                .node_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("epistia_state action='trash_restore' requires `node_id`")?;
            let outcome = c.restore_node(nid).await.map_err(|e| e.to_string())?;
            Ok(json!({
                "db": db_name,
                "namespace": ns,
                "outcome": outcome,
            }))
        }
        "node_history" => {
            let nid = p
                .node_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("epistia_state action='node_history' requires `node_id`")?;
            let versions = c.node_history(nid).await.map_err(|e| e.to_string())?;
            Ok(json!({
                "db": db_name,
                "namespace": ns,
                "node_id": nid,
                "versions": versions,
            }))
        }
        "edge_history" => {
            let eid = p
                .edge_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("epistia_state action='edge_history' requires `edge_id`")?;
            let versions = c.edge_history(eid).await.map_err(|e| e.to_string())?;
            Ok(json!({
                "db": db_name,
                "namespace": ns,
                "edge_id": eid,
                "versions": versions,
            }))
        }
        other => Err(format!(
            "unknown epistia_state action '{other}'; expected save_handoff, get_handoff, put_doc, get_doc, list_docs, delete_doc, audit_log, undo, redo, trash_list, trash_restore, node_history, or edge_history"
        )),
    }
}

// ── 13. epistia_ingest (direct CSV/TSV/JSON/XML & Markdown ingest + triage) ──

#[derive(Deserialize)]
struct IngestToolArgs {
    path: Option<String>,
    content: Option<String>,
    filename: Option<String>,
    source_uri: Option<String>,
    title: Option<String>,
    #[serde(default = "default_base_layer")]
    layer: String,
    #[serde(default = "default_auto_str")]
    mode: String,
    #[serde(default = "default_true_val")]
    update: bool,
    reference_date: Option<String>,
    #[serde(default = "default_none_str")]
    evaluate: String,
    semantic_layer: Option<String>,
    group_by: Option<String>,
    max_graph_records: Option<usize>,
    triage_scope: Option<String>,
    #[serde(default = "default_lazy_str")]
    triage_mode: String,
    #[serde(default)]
    entail: bool,
    db: Option<String>,
    namespace: Option<String>,
}

fn default_base_layer() -> String {
    "base".into()
}
fn default_auto_str() -> String {
    "auto".into()
}
fn default_none_str() -> String {
    "none".into()
}
fn default_lazy_str() -> String {
    "lazy".into()
}
fn default_true_val() -> bool {
    true
}

pub async fn tool_ingest(
    state: &McpState,
    args: Value,
    progress: Option<ProgressSink>,
) -> Result<Value, String> {
    let p: IngestToolArgs =
        serde_json::from_value(args).map_err(|e| format!("invalid args: {e}"))?;
    let (db_name, db_path, c) = state
        .resolve_context(p.db.as_deref(), p.namespace.as_deref())
        .await?;
    let ns = c.namespace().to_string();

    let (raw_bytes, inferred_name, resolved_uri) = if let Some(path_str) =
        p.path.as_deref().map(str::trim).filter(|s| !s.is_empty())
    {
        let path = Path::new(path_str);
        if !path.is_file() {
            return Err(format!("file not found: {path_str}"));
        }
        let bytes = std::fs::read(path).map_err(|e| format!("failed to read '{path_str}': {e}"))?;
        let fname = p
            .filename
            .clone()
            .or_else(|| path.file_name().and_then(|s| s.to_str()).map(str::to_string));
        let uri = p
            .source_uri
            .clone()
            .unwrap_or_else(|| format!("file://{}", path.display()));
        (bytes, fname, uri)
    } else if let Some(text) = p.content {
        let fname = p.filename.clone();
        let uri = p
            .source_uri
            .clone()
            .unwrap_or_else(|| format!("mcp://ingest/{}", fname.as_deref().unwrap_or("inline")));
        (text.into_bytes(), fname, uri)
    } else {
        return Err("epistia_ingest requires either `path` or `content`".into());
    };

    let kind = epistia_ingest::detect_input_kind(inferred_name.as_deref(), &raw_bytes);
    let force_md = p.mode.eq_ignore_ascii_case("markdown");
    let force_struct = p.mode.eq_ignore_ascii_case("structured");

    let struct_fmt = match kind {
        epistia_ingest::InputKind::Structured { format } if !force_md => Some(format),
        epistia_ingest::InputKind::BinaryDocument => {
            return Err(
                "Binary documents (PDF/DOCX/images) require conversion via `epistia-convert` (Docling) before MCP ingest."
                    .into(),
            );
        }
        _ if force_struct => {
            return Err(
                "mode='structured' requested, but content does not look like CSV, TSV, JSON, or XML"
                    .into(),
            );
        }
        _ => None,
    };

    let text = String::from_utf8(raw_bytes)
        .map_err(|_| "input must be valid UTF-8 text (CSV/TSV/JSON/XML/Markdown)".to_string())?;
    let title = p
        .title
        .clone()
        .or_else(|| inferred_name.clone())
        .unwrap_or_else(|| "Untitled Document".into());

    if let Some(format) = struct_fmt {
        report_progress(progress.as_ref(), 0.0, Some(2.0), format!("Ingesting structured {format:?} into '{}'", p.layer));
        let eval_mode = match p.evaluate.trim().to_ascii_lowercase().as_str() {
            "dataset" | "dataset_only" => epistia_ingest::StructuredEvalMode::DatasetOnly,
            "auto" => epistia_ingest::StructuredEvalMode::Auto,
            _ => epistia_ingest::StructuredEvalMode::None,
        };
        let opts = epistia_ingest::StructuredIngestOpts {
            source_uri: resolved_uri,
            title: Some(title),
            layer: p.layer.clone(),
            max_graph_records: p.max_graph_records.unwrap_or(250),
            group_by_column: p.group_by,
            eval_mode,
            semantic_layer: p.semantic_layer,
            reference_date: p.reference_date,
            ..Default::default()
        };
        let srep = epistia_ingest::ingest_structured(&c, &text, format, &opts).await?;
        report_progress(progress.as_ref(), 1.0, Some(2.0), "Structured base ingest complete");

        let mut eval_report: Option<Value> = None;
        if eval_mode != epistia_ingest::StructuredEvalMode::None {
            let path_ref = db_path
                .as_deref()
                .unwrap_or_else(|| Path::new("epistia.db"));
            let (cfg, fb, cd) =
                epistia_ingest::LlmConfig::load_with_fallback(path_ref, c.active_profile());
            let llm = epistia_ingest::build_llm(cfg, fb, cd)?;
            let erep =
                epistia_ingest::evaluate_structured_nodes(&c, llm.as_ref(), &srep.root_node_id, &opts)
                    .await?;
            eval_report = Some(serde_json::to_value(erep).map_err(|e| e.to_string())?);
        }

        let mut triage_report: Option<Value> = None;
        if let Some(scope) = p.triage_scope.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let tmode = match p.triage_mode.trim().to_ascii_lowercase().as_str() {
                "eager" => epistia_ingest::TriageMode::Eager,
                "conservative" => epistia_ingest::TriageMode::Conservative,
                _ => epistia_ingest::TriageMode::Lazy,
            };
            let topts = epistia_ingest::TriageOpts {
                scope_context: scope.to_string(),
                mode: tmode,
                ..Default::default()
            };
            let trep = epistia_ingest::triage_nodes(
                &c,
                std::slice::from_ref(&srep.root_node_id),
                &topts,
            )
            .await?;
            triage_report = Some(serde_json::to_value(trep).map_err(|e| e.to_string())?);
        }

        report_progress(progress.as_ref(), 2.0, Some(2.0), "Done");
        let mut out = json!({
            "db": db_name,
            "namespace": ns,
            "kind": "structured",
            "report": srep,
        });
        if let Some(er) = eval_report {
            out["evaluation"] = er;
        }
        if let Some(tr) = triage_report {
            out["triage"] = tr;
        }
        return Ok(out);
    }

    // Markdown / plain-text ingest via configured LLM
    let path_ref = db_path
        .as_deref()
        .unwrap_or_else(|| Path::new("epistia.db"));
    let (cfg, fb, cd) =
        epistia_ingest::LlmConfig::load_with_fallback(path_ref, c.active_profile());
    let llm = epistia_ingest::build_llm(cfg, fb, cd)?;
    let opts = epistia_ingest::IngestOpts {
        layer: p.layer.clone(),
        reference_date: p.reference_date,
        ..Default::default()
    };

    let prog_cb = progress.clone();
    let irep = if p.update {
        epistia_ingest::update_document_with_progress(
            &c,
            llm.as_ref(),
            &resolved_uri,
            &title,
            &text,
            &opts,
            move |pr| {
                report_progress(
                    prog_cb.as_ref(),
                    pr.unit_index as f64,
                    Some(pr.units_total.max(1) as f64),
                    format!("Ingested unit {}/{} ({})", pr.unit_index, pr.units_total, pr.heading),
                );
            },
        )
        .await?
    } else {
        epistia_ingest::ingest_document_with_progress(
            &c,
            llm.as_ref(),
            &resolved_uri,
            &title,
            &text,
            &opts,
            move |pr| {
                report_progress(
                    prog_cb.as_ref(),
                    pr.unit_index as f64,
                    Some(pr.units_total.max(1) as f64),
                    format!("Ingested unit {}/{} ({})", pr.unit_index, pr.units_total, pr.heading),
                );
            },
        )
        .await?
    };

    let mut verify_rep: Option<Value> = None;
    if p.entail && !irep.proposed_edge_ids.is_empty() && c.judge_provider().is_some() {
        report_progress(
            progress.as_ref(),
            irep.units_total as f64,
            Some((irep.units_total + 1) as f64),
            format!("Verifying {} proposed edge(s)", irep.proposed_edge_ids.len()),
        );
        let vr = epistia_ingest::verify_pending_with_concurrency(
            &c,
            Some(&irep.proposed_edge_ids),
            true,
            2,
        )
        .await?;
        verify_rep = Some(serde_json::to_value(vr).map_err(|e| e.to_string())?);
    }

    let mut triage_rep: Option<Value> = None;
    if let Some(scope) = p.triage_scope.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if !irep.touched_node_ids.is_empty() {
            let tmode = match p.triage_mode.trim().to_ascii_lowercase().as_str() {
                "eager" => epistia_ingest::TriageMode::Eager,
                "conservative" => epistia_ingest::TriageMode::Conservative,
                _ => epistia_ingest::TriageMode::Lazy,
            };
            let topts = epistia_ingest::TriageOpts {
                scope_context: scope.to_string(),
                mode: tmode,
                ..Default::default()
            };
            let prog_t = progress.clone();
            let trep = epistia_ingest::triage_nodes_with_progress(
                &c,
                &irep.touched_node_ids,
                &topts,
                move |tp| {
                    report_progress(
                        prog_t.as_ref(),
                        tp.processed as f64,
                        Some(tp.total.max(1) as f64),
                        format!("Triaged {}/{} nodes", tp.processed, tp.total),
                    );
                },
            )
            .await?;
            triage_rep = Some(serde_json::to_value(trep).map_err(|e| e.to_string())?);
        }
    }

    let mut out = json!({
        "db": db_name,
        "namespace": ns,
        "kind": "markdown",
        "report": irep,
    });
    if let Some(vr) = verify_rep {
        out["verification"] = vr;
    }
    if let Some(tr) = triage_rep {
        out["triage"] = tr;
    }
    Ok(out)
}

/// Generate copy-paste lifecycle hook & MCP integration templates for modern AI harnesses.
pub fn render_init_hooks(target: &str, db_dir: Option<&str>) -> String {
    let dir = db_dir.unwrap_or("~/.epistia");
    match target.trim().to_ascii_lowercase().as_str() {
        "claude" | "claude-code" => format!(
            r#"# Epistia MCP + Lifecycle Hooks for Claude Code
# 1. Register the MCP server:
#    claude mcp add epistia -- epistia-mcp --db-dir {dir}
#
# 2. Add to .claude/settings.json (or ~/.claude/settings.json):
{{
  "hooks": {{
    "SessionStart": [
      {{
        "hooks": [
          {{
            "type": "command",
            "command": "echo 'Epistia memory is active. Run epistia_briefing(cwd=PWD, compact=true) before non-trivial work.'"
          }}
        ]
      }}
    ],
    "PreCompact": [
      {{
        "hooks": [
          {{
            "type": "command",
            "command": "echo 'Before compacting: save current session handoff via epistia_state(action=\"save_handoff\") and persist durable architecture decisions via epistia_remember.'"
          }}
        ]
      }}
    ]
  }}
}}
"#
        ),
        "cursor" => format!(
            r#"# Epistia MCP + Rules for Cursor
# 1. Add to .cursor/mcp.json:
{{
  "mcpServers": {{
    "epistia": {{
      "command": "epistia-mcp",
      "args": ["--db-dir", "{dir}"]
    }}
  }}
}}

# 2. Add to .cursor/rules/epistia.mdc:
# - Start non-trivial tasks with `epistia_briefing(task=..., cwd=..., compact=true)`.
# - Pass `db` per call instead of switching global state when running parallel agents.
# - Save session handoffs with `epistia_state(action="save_handoff")` and durable ADRs with `epistia_remember(..., verify=true)`.
"#
        ),
        "antigravity" | "agy" => format!(
            r#"# Epistia MCP + Streamable HTTP for Antigravity / Shared Multi-Agent Harnesses
# Option A (local stdio per client):
#   command: epistia-mcp
#   args: ["--db-dir", "{dir}"]
#
# Option B (shared Streamable HTTP daemon for IDE + CLI + parallel subagents):
#   epistia-mcp --db-dir {dir} --http 127.0.0.1:8091
#   Endpoint: http://127.0.0.1:8091/mcp
#
# Recommended agent workflow:
#   - Session start: call `epistia_briefing(task=..., cwd=..., compact=true)` (0 LLM, <50 ms)
#   - Before refactors: use MCP prompt `preflight_refactor`
#   - Before /compact or session end: call `epistia_state(action="save_handoff", ...)`
"#
        ),
        _ => format!(
            r#"# Epistia MCP Lifecycle Integration (Claude Code / Cursor / Antigravity)
# Run with `--target claude`, `--target cursor`, or `--target antigravity` for tool-specific templates.
#
# Quick stdio launch:
#   epistia-mcp --db-dir {dir}
#
# Shared Streamable HTTP launch (multi-window / subagent safe):
#   epistia-mcp --db-dir {dir} --http 127.0.0.1:8091
"#
        ),
    }
}

/// Ensure `Arc` import is used if needed in future extensions.
#[allow(dead_code)]
fn _keep_arc(_: Arc<()>) {}
