//! 3-Track Graph-Context Selector (100% deterministic, 0 extra LLM calls).
//!
//! Before extracting knowledge from a new reading unit (chapter, section, or
//! paper), pulls a compact (~2-3 KB) slice of the *already-existing* graph so
//! the extractor reuses known entity labels, links new facts to prior chapters/
//! papers, and surfaces cross-document contradictions:
//!
//! - **Track 1 (Lexical label scan, <1 ms):** scans the unit text on word
//!   boundaries against all existing entity/concept labels in the namespace.
//! - **Track 2 (Multi-anchor hybrid recall, ~60-150 ms):** queries `epistia.recall`
//!   using 1-3 anchors (heading+opening, middle, closing) to catch paraphrases
//!   and semantically related concepts.
//! - **Track 3 (Short-term working memory + 1-hop edges):** carries over up to
//!   `max_recent` nodes touched by the previous unit (book continuity) and
//!   fetches 1-hop `confirmed`/`proposed` edges among the selected nodes.

use std::collections::{HashMap, HashSet};

use epistia::{Epistia, Node, RecallOpts};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::units::ReadingUnit;

#[derive(Debug, Clone)]
pub struct ContextOpts {
    pub max_nodes: usize,
    pub max_edges: usize,
    pub max_recent: usize,
    pub max_prompt_chars: usize,
}

impl Default for ContextOpts {
    fn default() -> Self {
        Self {
            max_nodes: 28,
            max_edges: 36,
            max_recent: 8,
            max_prompt_chars: 5500,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextNode {
    pub id: String,
    pub label: String,
    pub kind: String,
    pub body: String,
    /// Which track(s) surfaced this node: "lexical", "semantic", "recent", or "catalog".
    pub matched_by: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextEdge {
    pub src_label: String,
    pub relation: String,
    pub dst_label: String,
    pub note: Option<String>,
    pub status: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GraphContext {
    pub relation_labels: Vec<String>,
    #[serde(default)]
    pub relation_tags: Vec<(String, String)>,
    #[serde(default)]
    pub reference_date: Option<String>,
    pub nodes: Vec<ContextNode>,
    pub edges: Vec<ContextEdge>,
}

impl GraphContext {
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
            && self.edges.is_empty()
            && self.relation_labels.is_empty()
            && self.relation_tags.is_empty()
            && self.reference_date.is_none()
    }

    /// Render a compact, strictly bounded context block to prepend to the extraction prompt.
    pub fn format_for_prompt(&self, max_chars: usize) -> String {
        if self.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        if let Some(ref_date) = self.reference_date.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            out.push_str(&format!(
                "Document reference date: {ref_date} (use this ONLY to anchor explicit relative dates when setting optional `valid_from`/`valid_until`).\n"
            ));
        }
        if !self.nodes.is_empty() || !self.edges.is_empty() || !self.relation_labels.is_empty() || !self.relation_tags.is_empty() {
            out.push_str(
                "Existing Knowledge Graph Context (reuse exact labels when referring to the same entity/concept; do NOT re-emit unchanged existing nodes unless adding a new fact; link new edges to existing labels freely):\n",
            );
        }
        if !self.relation_tags.is_empty() {
            let tags: Vec<String> = self
                .relation_tags
                .iter()
                .take(16)
                .map(|(lbl, body)| format!("{lbl} ({})", truncate_str(body, 60)))
                .collect();
            out.push_str(&format!("Known relation tags: [{}]\n", tags.join("; ")));
        }
        if !self.relation_labels.is_empty() {
            let rels: Vec<&str> = self.relation_labels.iter().take(24).map(String::as_str).collect();
            out.push_str(&format!(
                "Known relation labels (prefer reusing these exact labels when semantically appropriate): [{}]\n",
                rels.join(", ")
            ));
        }
        if !self.nodes.is_empty() {
            out.push_str("Relevant existing nodes:\n");
            for n in &self.nodes {
                let body = truncate_str(&n.body, 180);
                let line = format!("- {} ({}): {}\n", n.label, n.kind, body);
                if out.len() + line.len() > max_chars {
                    break;
                }
                out.push_str(&line);
            }
        }
        if !self.edges.is_empty() && out.len() + 40 < max_chars {
            out.push_str("Relevant existing relations:\n");
            for e in &self.edges {
                let line = match &e.note {
                    Some(note) => format!(
                        "- {} —[{}]→ {} ({})\n",
                        e.src_label,
                        e.relation,
                        e.dst_label,
                        truncate_str(note, 120)
                    ),
                    None => format!("- {} —[{}]→ {}\n", e.src_label, e.relation, e.dst_label),
                };
                if out.len() + line.len() > max_chars {
                    break;
                }
                out.push_str(&line);
            }
        }
        out
    }
}

/// Select the most relevant slice of the existing graph for `unit`.
pub async fn select_context(
    c: &Epistia,
    unit: &ReadingUnit,
    recent_node_ids: &[String],
    opts: &ContextOpts,
) -> Result<GraphContext, String> {
    let ns = c.namespace();
    let rel_labels: Vec<String> = c
        .store()
        .top_relation_labels(ns, 24)
        .await
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|(lbl, _)| lbl)
        .collect();
    let relation_tags: Vec<(String, String)> = c
        .store()
        .list_relation_tags(ns)
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|t| (t.label, t.body))
        .collect();

    let all_nodes = c
        .list_nodes_by_kind(None, 500)
        .await
        .map_err(|e| e.to_string())?;
    if all_nodes.is_empty() {
        return Ok(GraphContext {
            relation_labels: rel_labels,
            relation_tags,
            reference_date: None,
            nodes: Vec::new(),
            edges: Vec::new(),
        });
    }

    let by_id: HashMap<String, Node> = all_nodes
        .iter()
        .filter_map(|n| n.id.clone().map(|id| (id, n.clone())))
        .collect();

    let mut chosen_ids: Vec<(String, &'static str)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    // Fast path for small graphs: if the entire namespace fits within `max_nodes`,
    // surface every node directly so nothing can be missed.
    if all_nodes.len() <= opts.max_nodes {
        for n in &all_nodes {
            if let Some(id) = &n.id {
                if seen.insert(id.clone()) {
                    chosen_ids.push((id.clone(), "catalog"));
                }
            }
        }
    } else {
        // Track 1: Exact word-boundary lexical scan of existing labels in `unit.text` (<1 ms).
        let text_lower = format!("{} {}", unit.heading.to_lowercase(), unit.text.to_lowercase());
        let mut lexical_hits: Vec<(&Node, usize)> = all_nodes
            .iter()
            .filter(|n| n.label.trim().len() >= 2)
            .filter(|n| contains_whole_phrase(&text_lower, &n.label.trim().to_lowercase()))
            .map(|n| (n, n.label.len()))
            .collect();
        // Prefer more specific (longer) entity names first.
        lexical_hits.sort_by_key(|a| std::cmp::Reverse(a.1));
        for (n, _) in lexical_hits.into_iter().take(opts.max_nodes) {
            if let Some(id) = &n.id {
                if seen.insert(id.clone()) {
                    chosen_ids.push((id.clone(), "lexical"));
                }
            }
        }

        // Track 2: Multi-anchor hybrid (or text) recall to catch paraphrases & related concepts.
        let anchors = build_search_anchors(unit);
        let mode_hybrid = c.embedder().is_some();
        for anchor in anchors {
            if chosen_ids.len() >= opts.max_nodes {
                break;
            }
            let r_opts = if mode_hybrid {
                RecallOpts::hybrid(8)
            } else {
                RecallOpts::text_only(8)
            };
            if let Ok(hits) = c.recall(&anchor, r_opts).await {
                for h in hits {
                    if chosen_ids.len() >= opts.max_nodes {
                        break;
                    }
                    if seen.insert(h.id.clone()) {
                        chosen_ids.push((h.id, "semantic"));
                    }
                }
            }
        }

        // Track 3: Short-term working memory from the previous unit/chapter.
        for rid in recent_node_ids.iter().take(opts.max_recent) {
            if chosen_ids.len() >= opts.max_nodes {
                break;
            }
            if by_id.contains_key(rid) && seen.insert(rid.clone()) {
                chosen_ids.push((rid.clone(), "recent"));
            }
        }
    }

    let nodes: Vec<ContextNode> = chosen_ids
        .iter()
        .filter_map(|(id, via)| {
            by_id.get(id).map(|n| ContextNode {
                id: id.clone(),
                label: n.label.clone(),
                kind: n.kind.clone(),
                body: n.body.clone(),
                matched_by: (*via).to_string(),
            })
        })
        .collect();

    let node_id_set: HashSet<&str> = nodes.iter().map(|n| n.id.as_str()).collect();
    let edges = load_edges_touching(c, ns, &node_id_set, opts.max_edges).await;

    Ok(GraphContext {
        relation_labels: rel_labels,
        relation_tags,
        reference_date: None,
        nodes,
        edges,
    })
}

async fn load_edges_touching(
    c: &Epistia,
    ns: &str,
    node_ids: &HashSet<&str>,
    max_edges: usize,
) -> Vec<ContextEdge> {
    if node_ids.is_empty() || max_edges == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let rows = c
        .store()
        .resolved_edges(
            ns,
            &[
                epistia::EdgeStatus::Confirmed,
                epistia::EdgeStatus::Tentative,
                epistia::EdgeStatus::Proposed,
            ],
            None,
        )
        .await
        .unwrap_or_default();
    for row in rows {
        if node_ids.contains(row.src.as_str()) || node_ids.contains(row.dst.as_str()) {
            let note = row
                .evidence
                .as_deref()
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
                .and_then(|v| v.get("note").and_then(Value::as_str).map(String::from))
                .filter(|s| !s.trim().is_empty());
            out.push(ContextEdge {
                src_label: row.src_label,
                relation: row.rel_label,
                dst_label: row.dst_label,
                note,
                status: row.status,
            });
            if out.len() >= max_edges {
                break;
            }
        }
    }
    out
}

fn build_search_anchors(unit: &ReadingUnit) -> Vec<String> {
    let text = unit.text.trim();
    if text.len() <= 800 {
        return vec![format!("{} {}", unit.heading, text)];
    }
    let mut anchors = Vec::new();
    // Anchor 1: heading + opening
    anchors.push(format!("{} {}", unit.heading, slice_prefix(text, 450)));
    // Anchor 2: middle slice (catches topics introduced halfway through the chapter)
    let mid = floor_char_boundary(text, text.len() / 2);
    anchors.push(slice_prefix(&text[mid..], 450).to_string());
    // Anchor 3: closing slice for longer chapters (> 3000 chars)
    if text.len() > 3000 {
        let tail = floor_char_boundary(text, text.len().saturating_sub(450));
        anchors.push(text[tail..].to_string());
    }
    anchors
}

fn contains_whole_phrase(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let mut start = 0usize;
    while let Some(idx) = haystack[start..].find(needle) {
        let abs = start + idx;
        let end = abs + needle.len();
        let left_ok = abs == 0 || !is_word_byte(bytes[abs - 1]);
        let right_ok = end == bytes.len() || !is_word_byte(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
        while start < haystack.len() && !haystack.is_char_boundary(start) {
            start += 1;
        }
    }
    false
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn slice_prefix(s: &str, max_bytes: usize) -> &str {
    &s[..floor_char_boundary(s, max_bytes)]
}

fn truncate_str(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        s.to_string()
    } else {
        format!("{}…", slice_prefix(s, max_bytes))
    }
}
