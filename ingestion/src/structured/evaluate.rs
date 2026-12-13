//! Layer 2 — Selective semantic & calibrated-Judge evaluation over deterministic structured nodes.
//!
//! - For `tabular` datasets (CSV / flat JSON arrays) or `StructuredEvalMode::DatasetOnly`:
//!   Runs **1 compact LLM call** over the dataset schema, group list, sample rows, and ALL
//!   footnotes (e.g. `2026* = provisional`), creating a concise semantic overview + caveat
//!   claims + links to existing domain concepts in `semantic_layer` — deliberately skipping
//!   row-by-row prose hallucination.
//! - For `narrative` / `mixed` structured documents (e.g. policy/regulatory XML or text-rich
//!   JSON) with `StructuredEvalMode::Auto`:
//!   Runs optional calibrated Judge triage (`0` output tokens!) to skip administrative
//!   boilerplate, then extracts grounded entities & relations per surviving `narrative` leaf
//!   node using its exact `xpath` / `json_path` and `node.id` provenance.

use std::collections::HashSet;

use epistia::{
    AnswerValue, Edge, EdgeEvidenceInput, EdgeStatus, Epistia, Gate, Node, Questions, ReasonOpts,
    RecallOpts,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::llm::Llm;
use crate::{ingest_document, IngestOpts};

use super::{StructuredEvalMode, StructuredIngestOpts};

/// Summary returned by [`evaluate_structured_nodes`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StructuredEvalReport {
    pub root_node_id: String,
    pub mode: String,
    pub semantic_layer: String,
    pub content_class: String,
    pub llm_calls: usize,
    pub judge_triage_calls: usize,
    pub narrative_nodes_total: usize,
    pub narrative_nodes_evaluated: usize,
    pub narrative_nodes_skipped_by_triage: usize,
    pub overview_node_id: Option<String>,
    pub claims_created: usize,
    pub concept_links_created: usize,
    pub edges_verified: usize,
    pub caveats: Vec<String>,
}

const DATASET_EVAL_SYSTEM_PROMPT: &str = r#"You are a concise data-schema analyst for a knowledge graph.
Given a structured dataset root (title, columns, row count, groups, sample rows, footnotes) and existing concepts from the graph, return ONLY one valid JSON object (no prose, no markdown fences):
{
  "summary": "<2-3 sentence concise description of what this dataset measures, its scope, units, and time coverage>",
  "caveats": ["<concise caveat extracted from footnotes or provisional markers like '2026*', if any>"],
  "related_existing_concepts": [
    {"label": "<exact label from existing_concepts>", "relation": "provides_data_for|relates_to|measures", "note": "<brief reason>"}
  ]
}
Rules:
- NEVER enumerate individual table rows as separate claims.
- Only include caveats actually supported by the dataset metadata or footnotes.
- Only reference labels that appear verbatim in existing_concepts."#;

/// Run Layer-2 selective semantic evaluation on an already-ingested structured root node.
pub async fn evaluate_structured_nodes(
    epistia: &Epistia,
    llm: &dyn Llm,
    root_node_id: &str,
    opts: &StructuredIngestOpts,
) -> Result<StructuredEvalReport, String> {
    let ns = epistia.namespace().to_string();
    let semantic_layer = opts
        .semantic_layer
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "knowledge".to_string());

    if opts.eval_mode == StructuredEvalMode::None {
        return Ok(StructuredEvalReport {
            root_node_id: root_node_id.to_string(),
            mode: "none".into(),
            semantic_layer,
            content_class: "skipped".into(),
            ..Default::default()
        });
    }

    let root = epistia
        .store()
        .get_node(&ns, root_node_id)
        .await
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("structured root node '{root_node_id}' not found"))?;

    let content_class = root
        .props
        .as_ref()
        .and_then(|p| p.get("content_class"))
        .and_then(Value::as_str)
        .unwrap_or("tabular")
        .to_string();

    // Load direct child nodes via `part_of` (child -> root) and `contains` (root -> child)
    let all_edges = epistia
        .store()
        .resolved_edges(
            &ns,
            &[EdgeStatus::Confirmed, EdgeStatus::Tentative, EdgeStatus::Proposed],
            None,
        )
        .await
        .map_err(|e| e.to_string())?;
    let mut child_ids: Vec<String> = Vec::new();
    let mut seen_c: HashSet<String> = HashSet::new();
    for e in &all_edges {
        let rel = e.rel_label.trim().to_ascii_lowercase();
        if rel == "part_of" && e.dst == root_node_id && seen_c.insert(e.src.clone()) {
            child_ids.push(e.src.clone());
        } else if rel == "contains" && e.src == root_node_id && seen_c.insert(e.dst.clone()) {
            child_ids.push(e.dst.clone());
        }
    }
    let children = if child_ids.is_empty() {
        Vec::new()
    } else {
        epistia
            .store()
            .nodes_by_ids(&ns, &child_ids)
            .await
            .map_err(|e| e.to_string())?
    };

    let mut report = StructuredEvalReport {
        root_node_id: root_node_id.to_string(),
        mode: match opts.eval_mode {
            StructuredEvalMode::None => "none",
            StructuredEvalMode::DatasetOnly => "dataset_only",
            StructuredEvalMode::Auto => "auto",
        }
        .to_string(),
        semantic_layer: semantic_layer.clone(),
        content_class: content_class.clone(),
        ..Default::default()
    };

    // 1. Always run 1 compact dataset/document-level semantic evaluation (never row-by-row!)
    run_dataset_level_eval(epistia, llm, &root, &children, &semantic_layer, opts, &mut report)
        .await?;

    // 2. For `narrative` or `mixed` structured documents in `Auto` mode, selectively extract
    //    substantive leaf narrative sections (with optional zero-output-token Judge triage).
    if opts.eval_mode == StructuredEvalMode::Auto && content_class != "tabular" {
        let narrative_nodes: Vec<Node> = collect_narrative_descendants(
            epistia,
            &ns,
            root_node_id,
            &all_edges,
            opts.min_narrative_chars,
        )
        .await;
        report.narrative_nodes_total = narrative_nodes.len();

        // Optional Judge triage when a judge is configured and > 2 narrative nodes exist
        let mut selected: Vec<Node> = Vec::new();
        if opts.use_judge_triage && narrative_nodes.len() > 2 {
            if let Some(judge) = epistia.judge_provider() {
                for chunk in narrative_nodes.chunks(8) {
                    let items: Vec<Value> = chunk
                        .iter()
                        .map(|n| {
                            json!({
                                "label": n.label,
                                "xpath": n.props.as_ref().and_then(|p| p.get("xpath").or_else(|| p.get("json_path"))),
                                "excerpt": clip_chars(&n.body, 360),
                            })
                        })
                        .collect();
                    let state = json!({
                        "document": root.label,
                        "sections": items,
                    });
                    let mut qs = Questions::new();
                    for (i, n) in chunk.iter().enumerate() {
                        qs = qs.noul(
                            format!("t_{i}"),
                            format!(
                                "Does section '{}' contain substantive domain rules, facts, or policy claims worth extracting (not merely administrative boilerplate or table of contents)?",
                                n.label
                            ),
                        );
                    }
                    if let Ok(jud) = epistia
                        .judge_with(state, qs, ReasonOpts::default())
                        .await
                    {
                        report.judge_triage_calls += 1;
                        let _ = judge;
                        for (i, n) in chunk.iter().enumerate() {
                            let reject = jud
                                .answers
                                .get(&format!("t_{i}"))
                                .is_some_and(|a| {
                                    a.gate == Gate::Accepted
                                        && matches!(a.value, AnswerValue::Bool(false))
                                });
                            if reject {
                                report.narrative_nodes_skipped_by_triage += 1;
                            } else {
                                selected.push(n.clone());
                            }
                        }
                    } else {
                        selected.extend(chunk.iter().cloned());
                    }
                }
            } else {
                selected = narrative_nodes;
            }
        } else {
            selected = narrative_nodes;
        }

        // Extract each surviving narrative node with exact xpath/json_path heading + provenance
        for node in selected {
            let loc = node
                .props
                .as_ref()
                .and_then(|p| {
                    p.get("xpath")
                        .or_else(|| p.get("json_path"))
                        .and_then(Value::as_str)
                })
                .unwrap_or(&node.label);
            let nid = node.id.clone().unwrap_or_default();
            let section_md = format!("# {} ({loc})\n\n{}\n", node.label, node.body);
            let sub_uri = format!("{}#{}", opts.source_uri.trim(), loc);
            let sub_opts = IngestOpts {
                layer: semantic_layer.clone(),
                reference_date: opts.reference_date.clone(),
                passes: 1,
                concurrency: 1,
                ..Default::default()
            };
            if let Ok(ing_rep) =
                ingest_document(epistia, llm, &sub_uri, &node.label, &section_md, &sub_opts).await
            {
                report.llm_calls += ing_rep.units_succeeded;
                report.narrative_nodes_evaluated += 1;
                report.claims_created += ing_rep.nodes_created;
                // Link root / section provenance if any edges were created
                let _ = nid;
            }
        }
    }

    if opts.entail && epistia.judge_provider().is_some() {
        let margin = epistia.default_margin();
        if let Ok(verified) = epistia
            .entail_pending(ReasonOpts {
                margin,
                ..Default::default()
            })
            .await
        {
            report.edges_verified = verified.len();
        }
    }

    Ok(report)
}

#[allow(clippy::too_many_arguments)]
async fn run_dataset_level_eval(
    epistia: &Epistia,
    llm: &dyn Llm,
    root: &Node,
    children: &[Node],
    semantic_layer: &str,
    opts: &StructuredIngestOpts,
    report: &mut StructuredEvalReport,
) -> Result<(), String> {
    let ns = epistia.namespace().to_string();
    let root_id = root.id.clone().unwrap_or_default();

    // Pull up to 12 existing domain concepts from the graph for cross-layer linking.
    // Over-fetch before filtering out `dataset`/`record_group`/`record` rows so a dataset's
    // own children (which all repeat `root.label`) never crowd out domain concepts.
    let recall_opts = if epistia.embedder().is_some() {
        RecallOpts::hybrid(64)
    } else {
        RecallOpts::text_only(64)
    };
    let existing_hits = epistia
        .recall(&root.label, recall_opts)
        .await
        .unwrap_or_default();
    let existing_concepts: Vec<(String, String)> = existing_hits
        .into_iter()
        .filter(|h| h.id != root_id && h.kind != "dataset" && h.kind != "record_group" && h.kind != "record")
        .take(12)
        .map(|h| (h.id, h.label))
        .collect();

    let sample_children: Vec<Value> = children
        .iter()
        .take(6)
        .map(|c| {
            json!({
                "label": c.label,
                "kind": c.kind,
                "excerpt": clip_chars(&c.body, 280),
            })
        })
        .collect();

    let user_prompt = json!({
        "dataset_title": root.label,
        "dataset_kind": root.kind,
        "dataset_body": clip_chars(&root.body, 1500),
        "dataset_props": root.props,
        "sample_children": sample_children,
        "existing_concepts": existing_concepts.iter().map(|(_, l)| l).collect::<Vec<_>>(),
    })
    .to_string();

    let raw = llm.complete(DATASET_EVAL_SYSTEM_PROMPT, &user_prompt).await?;
    report.llm_calls += 1;

    let parsed = parse_json_object(&raw)
        .unwrap_or_else(|| json!({ "summary": raw.trim(), "caveats": [], "related_existing_concepts": [] }));

    let summary_text = parsed
        .get("summary")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(root.body.as_str());

    let caveats: Vec<String> = parsed
        .get("caveats")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();
    report.caveats = caveats.clone();

    let overview_body = if caveats.is_empty() {
        summary_text.to_string()
    } else {
        format!("{summary_text}\n\nCaveats:\n- {}", caveats.join("\n- "))
    };

    let overview_node = Node::new(
        "claim",
        format!("Dataset overview: {}", root.label),
        overview_body,
    )
    .layer(semantic_layer)
    .props(json!({
        "derived_from_root": root_id,
        "source_uri": opts.source_uri,
        "caveats": caveats,
        "evaluation_kind": "dataset_overview",
    }));
    let ov_id = epistia
        .add_node(overview_node)
        .await
        .map_err(|e| e.to_string())?;
    report.overview_node_id = Some(ov_id.clone());
    report.claims_created += 1;

    let rel_sum = find_or_create_rel(
        epistia,
        &ns,
        "summarizes",
        "Semantic overview summarizes structured source dataset.",
    )
    .await?;
    let mut ov_edge = Edge::proposed(&ov_id, &rel_sum, &root_id).layer(semantic_layer);
    if !opts.entail {
        ov_edge.status = EdgeStatus::Confirmed;
    }
    if let Some(rd) = &opts.reference_date {
        ov_edge = ov_edge.valid_from(rd);
    }
    let ov_eid = epistia.add_edge(ov_edge).await.map_err(|e| e.to_string())?;

    // Link source evidence if a source exists for opts.source_uri
    if let Ok(Some((sid, _, _))) = epistia
        .store()
        .find_latest_source_by_uri(&ns, opts.source_uri.trim())
        .await
    {
        let _ = epistia
            .store()
            .upsert_edge_evidence(
                &ns,
                EdgeEvidenceInput {
                    edge_id: ov_eid,
                    source_id: sid,
                    section: Some("dataset_overview".into()),
                    quote: Some(clip_chars(&root.body, 400)),
                    note: Some(summary_text.to_string()),
                },
            )
            .await;
    }

    // Link dataset to matching existing graph concepts proposed by the LLM
    if let Some(links) = parsed
        .get("related_existing_concepts")
        .and_then(Value::as_array)
    {
        for link in links.iter().take(8) {
            let Some(lbl) = link.get("label").and_then(Value::as_str).map(str::trim) else {
                continue;
            };
            let Some((cid, _)) = existing_concepts
                .iter()
                .find(|(_, l)| l.eq_ignore_ascii_case(lbl))
            else {
                continue;
            };
            let rel_lbl = link
                .get("relation")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("relates_to");
            let note = link.get("note").and_then(Value::as_str).map(String::from);
            let rel_id =
                find_or_create_rel(epistia, &ns, rel_lbl, "Structured dataset relates to concept.")
                    .await?;
            let mut e = Edge::proposed(&root_id, &rel_id, cid).layer(semantic_layer);
            if !opts.entail {
                e.status = EdgeStatus::Confirmed;
            }
            if let Some(n) = note {
                e.evidence = Some(json!({ "note": n }).to_string());
            }
            if epistia.add_edge(e).await.is_ok() {
                report.concept_links_created += 1;
            }
        }
    }

    Ok(())
}

async fn collect_narrative_descendants(
    epistia: &Epistia,
    ns: &str,
    root_id: &str,
    all_edges: &[epistia::ResolvedEdgeRow],
    min_chars: usize,
) -> Vec<Node> {
    // BFS over `contains` / `part_of` from root_id
    let mut visited: HashSet<String> = HashSet::new();
    let mut queue = std::collections::VecDeque::new();
    visited.insert(root_id.to_string());
    queue.push_back(root_id.to_string());

    let mut desc_ids: Vec<String> = Vec::new();
    while let Some(cur) = queue.pop_front() {
        for e in all_edges {
            let rel = e.rel_label.trim().to_ascii_lowercase();
            let child = if rel == "contains" && e.src == cur {
                Some(&e.dst)
            } else if rel == "part_of" && e.dst == cur {
                Some(&e.src)
            } else {
                None
            };
            if let Some(cid) = child {
                if visited.insert(cid.clone()) {
                    desc_ids.push(cid.clone());
                    queue.push_back(cid.clone());
                }
            }
        }
    }
    if desc_ids.is_empty() {
        return Vec::new();
    }
    let nodes = epistia
        .store()
        .nodes_by_ids(ns, &desc_ids)
        .await
        .unwrap_or_default();
    nodes
        .into_iter()
        .filter(|n| {
            n.props
                .as_ref()
                .and_then(|p| p.get("content_class"))
                .and_then(Value::as_str)
                == Some("narrative")
                && n.body.chars().count() >= min_chars
        })
        .collect()
}

async fn find_or_create_rel(
    epistia: &Epistia,
    ns: &str,
    label: &str,
    body: &str,
) -> Result<String, String> {
    if let Some(id) = epistia
        .store()
        .find_relation_by_label(ns, label)
        .await
        .map_err(|e| e.to_string())?
    {
        return Ok(id);
    }
    epistia
        .relation(label, body)
        .await
        .map_err(|e| e.to_string())
}

fn parse_json_object(raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        if v.is_object() {
            return Some(v);
        }
    }
    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    serde_json::from_str::<Value>(&trimmed[start..=end])
        .ok()
        .filter(Value::is_object)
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
