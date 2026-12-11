//! Deterministic verbatim source-span resolution for `AskResult`.
//!
//! Zero LLM and zero Judge calls: extracts referenced `node_id`s and `edge_id`s
//! from an [`AskResult`] and hydrates them with verbatim `edge_evidence` quotes
//! and exact `mention` + `source` UTF-8 character slices.

use std::collections::{HashMap, HashSet};

use epistia::Epistia;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::execute::AskResult;

const DEFAULT_MAX_SPANS_PER_ITEM: usize = 3;
const MAX_SPANS_PER_ITEM_CAP: usize = 20;
const MAX_TOTAL_SPANS: usize = 120;
const DEFAULT_SPAN_MARGIN_CHARS: usize = 120;
const MAX_QUOTE_CHARS: usize = 900;

/// Verbatim source citation attached to an [`AskResult`] when `include_source_spans` is enabled.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SourceCitation {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edge_id: Option<String>,
    pub source_id: String,
    pub source_uri: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub section: Option<String>,
    pub quote: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub char_start: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub char_end: Option<usize>,
}

/// Extract referenced node IDs and edge IDs from an `AskResult` and resolve verbatim
/// source citations from `edge_evidence` and `mention` + `source` tables.
pub async fn resolve_source_spans_for_result(
    c: &Epistia,
    res: &AskResult,
    max_per_item: Option<usize>,
) -> Vec<SourceCitation> {
    let per_item = max_per_item
        .unwrap_or(DEFAULT_MAX_SPANS_PER_ITEM)
        .clamp(1, MAX_SPANS_PER_ITEM_CAP);

    let (node_ids, edge_ids) = collect_referenced_ids(res);
    if node_ids.is_empty() && edge_ids.is_empty() {
        return Vec::new();
    }

    let mut out: Vec<SourceCitation> = Vec::new();
    #[allow(clippy::type_complexity)]
    let mut seen_keys: HashSet<(String, String, Option<usize>, Option<usize>, String)> =
        HashSet::new();

    // 1. Verbatim edge_evidence quotes for referenced edges
    if !edge_ids.is_empty() {
        if let Ok(ev_map) = c.store().edge_evidence_for_edges(c.namespace(), &edge_ids).await {
            for eid in &edge_ids {
                if out.len() >= MAX_TOTAL_SPANS {
                    break;
                }
                let Some(rows) = ev_map.get(eid) else {
                    continue;
                };
                let mut added_for_edge = 0usize;
                for row in rows {
                    if added_for_edge >= per_item || out.len() >= MAX_TOTAL_SPANS {
                        break;
                    }
                    let quote_raw = row
                        .quote
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .or_else(|| row.note.as_deref().map(str::trim).filter(|s| !s.is_empty()));
                    let Some(q) = quote_raw else {
                        continue;
                    };
                    let quote = clip_chars(q, MAX_QUOTE_CHARS);
                    let uri = row
                        .source_uri
                        .clone()
                        .unwrap_or_else(|| row.source_id.clone());
                    let key = (
                        row.source_id.clone(),
                        uri.clone(),
                        None,
                        None,
                        quote.clone(),
                    );
                    if seen_keys.insert(key) {
                        out.push(SourceCitation {
                            node_id: None,
                            edge_id: Some(eid.clone()),
                            source_id: row.source_id.clone(),
                            source_uri: uri,
                            section: row.section.clone(),
                            quote,
                            char_start: None,
                            char_end: None,
                        });
                        added_for_edge += 1;
                    }
                }
            }
        }
    }

    // 2. Exact mention + source slices for referenced nodes
    if !node_ids.is_empty() && out.len() < MAX_TOTAL_SPANS {
        if let Ok(mentions_map) = c.store().mentions_for_nodes(&node_ids).await {
            let mut source_ids: Vec<String> = Vec::new();
            let mut seen_src: HashSet<String> = HashSet::new();
            for nid in &node_ids {
                if let Some(ms) = mentions_map.get(nid) {
                    for m in ms.iter().take(per_item) {
                        if seen_src.insert(m.source_id.clone()) {
                            source_ids.push(m.source_id.clone());
                        }
                    }
                }
            }
            let sources: HashMap<String, (String, String)> = if source_ids.is_empty() {
                HashMap::new()
            } else {
                c.store()
                    .sources_by_ids(&source_ids)
                    .await
                    .unwrap_or_default()
            };

            for nid in &node_ids {
                if out.len() >= MAX_TOTAL_SPANS {
                    break;
                }
                let Some(ms) = mentions_map.get(nid) else {
                    continue;
                };
                let mut added_for_node = 0usize;
                for m in ms {
                    if added_for_node >= per_item || out.len() >= MAX_TOTAL_SPANS {
                        break;
                    }
                    let Some((uri, payload)) = sources.get(&m.source_id) else {
                        continue;
                    };
                    let (quote, cs, ce) = slice_source_window(payload, m.char_start, m.char_end);
                    if quote.is_empty() {
                        continue;
                    }
                    let key = (
                        m.source_id.clone(),
                        uri.clone(),
                        cs,
                        ce,
                        quote.clone(),
                    );
                    if seen_keys.insert(key) {
                        out.push(SourceCitation {
                            node_id: Some(nid.clone()),
                            edge_id: None,
                            source_id: m.source_id.clone(),
                            source_uri: uri.clone(),
                            section: None,
                            quote,
                            char_start: cs,
                            char_end: ce,
                        });
                        added_for_node += 1;
                    }
                }
            }
        }
    }

    out
}

fn push_unique(vec: &mut Vec<String>, seen: &mut HashSet<String>, id: &str) {
    let trimmed = id.trim();
    if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
        vec.push(trimmed.to_string());
    }
}

fn collect_referenced_ids(res: &AskResult) -> (Vec<String>, Vec<String>) {
    let mut node_ids: Vec<String> = Vec::new();
    let mut edge_ids: Vec<String> = Vec::new();
    let mut seen_nodes: HashSet<String> = HashSet::new();
    let mut seen_edges: HashSet<String> = HashSet::new();

    for sc in &res.subject_checks {
        push_unique(&mut node_ids, &mut seen_nodes, &sc.node_id);
    }
    for ce in &res.counterexamples {
        extract_ids_from_value(ce, &mut node_ids, &mut seen_nodes, &mut edge_ids, &mut seen_edges);
    }
    extract_ids_from_value(
        &res.data,
        &mut node_ids,
        &mut seen_nodes,
        &mut edge_ids,
        &mut seen_edges,
    );

    (node_ids, edge_ids)
}

fn extract_ids_from_value(
    v: &Value,
    node_ids: &mut Vec<String>,
    seen_nodes: &mut HashSet<String>,
    edge_ids: &mut Vec<String>,
    seen_edges: &mut HashSet<String>,
) {
    let Some(obj) = v.as_object() else {
        if let Some(arr) = v.as_array() {
            for item in arr {
                extract_ids_from_value(item, node_ids, seen_nodes, edge_ids, seen_edges);
            }
        }
        return;
    };

    for key in ["winner_id", "node_id", "target_id", "src", "dst", "node_a_id", "node_b_id"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            push_unique(node_ids, seen_nodes, s);
        }
    }
    for key in ["edge_id", "edge_a_id", "edge_b_id"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            push_unique(edge_ids, seen_edges, s);
        }
    }
    if let Some(arr) = obj.get("supporting_node_ids").and_then(Value::as_array) {
        for s in arr.iter().filter_map(Value::as_str) {
            push_unique(node_ids, seen_nodes, s);
        }
    }
    if let Some(arr) = obj.get("tentative_edge_ids").and_then(Value::as_array) {
        for s in arr.iter().filter_map(Value::as_str) {
            push_unique(edge_ids, seen_edges, s);
        }
    }

    // Known node lists where `"id"` is a node ID
    for list_key in [
        "top_answers",
        "matches",
        "uncertain",
        "nodes",
        "seeds",
        "neighbors",
        "violations",
        "summaries",
        "supporting_nodes",
    ] {
        if let Some(arr) = obj.get(list_key).and_then(Value::as_array) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(Value::as_str) {
                    push_unique(node_ids, seen_nodes, id);
                }
                extract_ids_from_value(item, node_ids, seen_nodes, edge_ids, seen_edges);
            }
        }
    }

    // Known edge lists where `"id"` is an edge ID
    for list_key in ["edges"] {
        if let Some(arr) = obj.get(list_key).and_then(Value::as_array) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(Value::as_str) {
                    push_unique(edge_ids, seen_edges, id);
                }
                extract_ids_from_value(item, node_ids, seen_nodes, edge_ids, seen_edges);
            }
        }
    }

    // Nested structured arrays (conflicts, claims, rules, groups, paths)
    for nested_key in ["winner", "conflicts", "uncertain_pairs", "claims", "rules", "groups", "paths"] {
        if let Some(sub) = obj.get(nested_key) {
            if nested_key == "winner" {
                if let Some(id) = sub.get("id").and_then(Value::as_str) {
                    push_unique(node_ids, seen_nodes, id);
                }
            }
            extract_ids_from_value(sub, node_ids, seen_nodes, edge_ids, seen_edges);
        }
    }
}

fn slice_source_window(
    payload: &str,
    char_start: Option<i64>,
    char_end: Option<i64>,
) -> (String, Option<usize>, Option<usize>) {
    if payload.is_empty() {
        return (String::new(), None, None);
    }
    let total_chars = payload.chars().count();
    let (raw_start, raw_end) = match (char_start, char_end) {
        (Some(s), Some(e)) if s >= 0 && e >= s => (s as usize, e as usize),
        (Some(s), None) if s >= 0 => (s as usize, (s as usize).saturating_add(240)),
        _ => {
            let end = total_chars.min(MAX_QUOTE_CHARS);
            let slice: String = payload.chars().take(end).collect();
            return (slice.trim().to_string(), Some(0), Some(end));
        }
    };
    let s_clamped = raw_start.min(total_chars);
    let e_clamped = raw_end.min(total_chars).max(s_clamped);
    let win_start = s_clamped.saturating_sub(DEFAULT_SPAN_MARGIN_CHARS);
    let win_end = (e_clamped + DEFAULT_SPAN_MARGIN_CHARS).min(total_chars);
    let mut slice: String = payload
        .chars()
        .skip(win_start)
        .take(win_end.saturating_sub(win_start))
        .collect();
    if slice.chars().count() > MAX_QUOTE_CHARS {
        slice = clip_chars(&slice, MAX_QUOTE_CHARS);
    }
    (slice.trim().to_string(), Some(s_clamped), Some(e_clamped))
}

fn clip_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}
