//! Uniform Per-Node Incremental Materialization (`epistia-ingest::materialize`).
//!
//! Generalizes Layer-2 semantic extraction across **both** unstructured text nodes
//! (articles, policy sections, document passages) and structured source roots
//! (`dataset`, `structured_document` from CSV/TSV/JSON/XML ingest):
//!
//! - Works identically for **eager** workflows (call [`materialize_nodes`] directly on any
//!   list of `base` nodes without ever running triage) and **lazy on-demand** workflows
//!   (deepen 1–5 `deferred` nodes in seconds when surfaced by `epistia-ask`).
//! - Uses a stable, isolated per-node source URI (`epistia://materialize/{target_layer}/{node_id}`)
//!   so materializing or updating node C **never** supersedes or disturbs previously materialized
//!   nodes A and B in `target_layer`.
//! - Computes `sha256(label + "\n" + body)` and skips unchanged nodes in 0 ms / 0 LLM calls.
//! - Attaches deterministic `Confirmed` provenance edges (default `derived_from`) linking
//!   extracted overlay nodes back to the source `base` node.
//! - Runs surgical P1 entailment + P4 contradiction checks **only** on edges newly proposed by
//!   this materialization run.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use epistia::{Edge, EdgeStatus, Epistia, Node, NodeUpdate};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::communities::{build_community_summaries, SummaryBuildOpts};
use crate::llm::Llm;
use crate::structured::{evaluate_structured_nodes, StructuredEvalMode, StructuredIngestOpts};
use crate::triage::{node_content_hash, TriageTier};
use crate::{update_document_with_progress, verify_pending_with_concurrency, IngestOpts};

/// Options for [`materialize_nodes`] and [`materialize_nodes_with_progress`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterializeOpts {
    /// Target overlay layer for extracted knowledge nodes & edges (e.g. `"knowledge"`).
    #[serde(default = "default_target_layer")]
    pub target_layer: String,
    /// Optional ISO-8601 reference date anchor for temporal edges.
    #[serde(default)]
    pub reference_date: Option<String>,
    /// Optional domain/scope hint prepended to extraction context.
    #[serde(default)]
    pub context_hint: Option<String>,
    /// Skip nodes whose `materialized_hash == sha256(label + "\n" + body)` for `target_layer` (0 LLM calls). Default: `true`.
    #[serde(default = "default_true")]
    pub skip_unchanged: bool,
    /// Automatically promote `deferred` / `out_of_scope` nodes to `eager` (`triage_source = "on_demand"`). Default: `true`.
    #[serde(default = "default_true")]
    pub promote_on_materialize: bool,
    /// Bounded parallelism across distinct nodes (and P1/P4 entailment waves). Default: `4`.
    #[serde(default = "default_concurrency")]
    pub concurrency: usize,
    /// Run surgical P1 entailment + P4 contradiction checks ONLY on edges proposed by this run. Default: `true`.
    #[serde(default = "default_true")]
    pub entail: bool,
    /// Run P4 contradiction checks alongside P1 entailment when `entail == true`. Default: `true`.
    #[serde(default = "default_true")]
    pub check_contradictions: bool,
    /// Incrementally refresh 2-level community summaries ONLY if at least 1 node was materialized. Default: `false`.
    #[serde(default)]
    pub refresh_summaries: bool,
    /// Structured eval mode when a target node is a `dataset` / `structured_document`. Default: `StructuredEvalMode::Auto`.
    #[serde(default = "default_structured_eval_mode")]
    pub structured_eval_mode: StructuredEvalMode,
    /// Optional provenance relation label linking extracted nodes back to the base source node. Default: `Some("derived_from")`.
    #[serde(default = "default_provenance_rel")]
    pub provenance_relation: Option<String>,
    /// Optional explicit language label passed to text extraction (default: auto-detect).
    #[serde(default)]
    pub language: Option<String>,
}

fn default_target_layer() -> String {
    "knowledge".to_string()
}

fn default_true() -> bool {
    true
}

fn default_concurrency() -> usize {
    4
}

fn default_structured_eval_mode() -> StructuredEvalMode {
    StructuredEvalMode::Auto
}

fn default_provenance_rel() -> Option<String> {
    Some("derived_from".to_string())
}

impl Default for MaterializeOpts {
    fn default() -> Self {
        Self {
            target_layer: default_target_layer(),
            reference_date: None,
            context_hint: None,
            skip_unchanged: true,
            promote_on_materialize: true,
            concurrency: default_concurrency(),
            entail: true,
            check_contradictions: true,
            refresh_summaries: false,
            structured_eval_mode: StructuredEvalMode::Auto,
            provenance_relation: default_provenance_rel(),
            language: None,
        }
    }
}

/// Progress update emitted for each node processed by [`materialize_nodes_with_progress`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterializeProgress {
    pub index: usize,
    pub total: usize,
    pub node_id: String,
    pub label: String,
    /// `"skipped_unchanged" | "materialized" | "failed"`
    pub status: String,
}

/// Aggregate result of [`materialize_nodes`] / [`materialize_nodes_with_progress`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MaterializeReport {
    pub nodes_requested: usize,
    pub nodes_materialized: usize,
    pub nodes_skipped_unchanged: usize,
    pub nodes_failed: usize,
    pub extracted_nodes_created: usize,
    pub extracted_nodes_reused: usize,
    pub edges_proposed: usize,
    pub edges_confirmed: usize,
    pub edges_rejected: usize,
    pub edges_uncertain: usize,
    pub contradictions_found: usize,
    pub errors: Vec<String>,
    pub elapsed_ms: u64,
}

fn is_structured_source_node(node: &Node) -> bool {
    let k = node.kind.trim().to_ascii_lowercase();
    if k == "dataset" || k == "structured_document" {
        return true;
    }
    if let Some(props) = &node.props {
        if props.get("structured").and_then(Value::as_bool) == Some(true) {
            return true;
        }
        if let Some(fmt) = props.get("format").and_then(Value::as_str) {
            if matches!(
                fmt.trim().to_ascii_lowercase().as_str(),
                "csv" | "tsv" | "json" | "xml"
            ) {
                return true;
            }
        }
    }
    false
}

fn is_already_materialized_for_layer(
    props: &Option<Value>,
    target_layer: &str,
    content_hash: &str,
) -> bool {
    let Some(p) = props.as_ref() else {
        return false;
    };
    if let Some(by_layer) = p.get("materialized_by_layer").and_then(Value::as_object) {
        if let Some(entry) = by_layer.get(target_layer) {
            if entry.get("hash").and_then(Value::as_str) == Some(content_hash) {
                return true;
            }
        }
    }
    p.get("materialized_layer").and_then(Value::as_str) == Some(target_layer)
        && p.get("materialized_hash").and_then(Value::as_str) == Some(content_hash)
}

async fn ensure_provenance_edges(
    client: &Epistia,
    rel_label: &str,
    target_layer: &str,
    source_node_id: &str,
    extracted_node_ids: &[String],
) -> Result<(), String> {
    let clean_rel = rel_label.trim();
    if clean_rel.is_empty() || extracted_node_ids.is_empty() {
        return Ok(());
    }
    let ns = client.namespace();
    let rel_id = client
        .relation(
            clean_rel,
            "Indicates that the subject knowledge node was materialized or derived from the target source node.",
        )
        .await
        .map_err(|e| e.to_string())?;

    let mut seen: HashSet<&str> = HashSet::new();
    for nid in extracted_node_ids {
        if nid == source_node_id || !seen.insert(nid.as_str()) {
            continue;
        }
        let existing = client
            .store()
            .find_edge_by_endpoints_and_rel(ns, nid, clean_rel, source_node_id)
            .await
            .map_err(|e| e.to_string())?;
        if existing.is_some() {
            continue;
        }
        let mut edge = Edge::proposed(nid, &rel_id, source_node_id).layer(target_layer);
        edge.status = EdgeStatus::Confirmed;
        client
            .add_edge(edge)
            .await
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

async fn mark_node_materialized(
    client: &Epistia,
    node: &Node,
    node_id: &str,
    target_layer: &str,
    content_hash: &str,
    extracted_count: usize,
    promote_on_materialize: bool,
) -> Result<(), String> {
    let now = epistia::temporal::now_utc_iso();
    let mut map = serde_json::Map::new();
    map.insert("materialization_state".into(), json!("materialized"));
    map.insert("materialized_layer".into(), json!(target_layer));
    map.insert("materialized_hash".into(), json!(content_hash));
    map.insert("materialized_at".into(), json!(now));
    map.insert("materialized_node_count".into(), json!(extracted_count));
    map.insert(
        "materialized_by_layer".into(),
        json!({
            target_layer: {
                "hash": content_hash,
                "at": now,
                "node_count": extracted_count,
            }
        }),
    );

    if promote_on_materialize {
        let prev_tier = node
            .props
            .as_ref()
            .and_then(|p| p.get("triage_tier"))
            .and_then(Value::as_str);
        let prev_src = node
            .props
            .as_ref()
            .and_then(|p| p.get("triage_source"))
            .and_then(Value::as_str);
        if matches!(prev_tier, Some("deferred") | Some("out_of_scope") | None) {
            map.insert("triage_tier".into(), json!(TriageTier::Eager.as_str()));
            if prev_src != Some("manual") {
                map.insert("triage_source".into(), json!("on_demand"));
                map.insert(
                    "triage_reason".into(),
                    json!("Promoted on demand during materialization"),
                );
            }
        }
    }

    client
        .update_node(node_id, NodeUpdate::merge_props(Value::Object(map)))
        .await
        .map_err(|e| e.to_string())?;
    Ok(())
}

struct SingleNodeOutcome {
    node_id: String,
    label: String,
    status: &'static str,
    created: usize,
    reused: usize,
    proposed_edge_ids: Vec<String>,
    edges_confirmed_inline: usize,
    error: Option<String>,
}

async fn materialize_single_node(
    client: &Epistia,
    llm: &dyn Llm,
    node_id: String,
    node: Node,
    target_layer: &str,
    opts: &MaterializeOpts,
) -> SingleNodeOutcome {
    let content_hash = node_content_hash(&node.label, &node.body);

    // 1. Structured source root dispatcher (CSV/TSV/JSON/XML v0.3.0)
    if is_structured_source_node(&node) {
        let eval_mode = if opts.structured_eval_mode == StructuredEvalMode::None {
            StructuredEvalMode::DatasetOnly
        } else {
            opts.structured_eval_mode
        };
        let struct_opts = StructuredIngestOpts {
            source_uri: format!("epistia://materialize/{target_layer}/{node_id}"),
            title: Some(node.label.clone()),
            layer: node.layer.clone(),
            eval_mode,
            semantic_layer: Some(target_layer.to_string()),
            reference_date: opts.reference_date.clone(),
            ..Default::default()
        };
        match evaluate_structured_nodes(client, llm, &node_id, &struct_opts).await {
            Ok(srep) => {
                let mut prov_targets: Vec<String> = Vec::new();
                if let Some(ov) = &srep.overview_node_id {
                    prov_targets.push(ov.clone());
                }
                if let Some(rel) = opts.provenance_relation.as_deref() {
                    if let Err(e) =
                        ensure_provenance_edges(client, rel, target_layer, &node_id, &prov_targets)
                            .await
                    {
                        return SingleNodeOutcome {
                            node_id,
                            label: node.label,
                            status: "failed",
                            created: 0,
                            reused: 0,
                            proposed_edge_ids: Vec::new(),
                            edges_confirmed_inline: 0,
                            error: Some(format!("provenance edge error: {e}")),
                        };
                    }
                }
                let created_total =
                    usize::from(srep.overview_node_id.is_some()) + srep.claims_created;
                if let Err(e) = mark_node_materialized(
                    client,
                    &node,
                    &node_id,
                    target_layer,
                    &content_hash,
                    created_total,
                    opts.promote_on_materialize,
                )
                .await
                {
                    return SingleNodeOutcome {
                        node_id,
                        label: node.label,
                        status: "failed",
                        created: created_total,
                        reused: 0,
                        proposed_edge_ids: Vec::new(),
                        edges_confirmed_inline: srep.edges_verified,
                        error: Some(format!("props update error: {e}")),
                    };
                }
                SingleNodeOutcome {
                    node_id,
                    label: node.label,
                    status: "materialized",
                    created: created_total,
                    reused: 0,
                    proposed_edge_ids: Vec::new(),
                    edges_confirmed_inline: srep.edges_verified,
                    error: None,
                }
            }
            Err(err) => {
                let msg = format!("node '{}' ({node_id}): {err}", node.label);
                SingleNodeOutcome {
                    node_id,
                    label: node.label,
                    status: "failed",
                    created: 0,
                    reused: 0,
                    proposed_edge_ids: Vec::new(),
                    edges_confirmed_inline: 0,
                    error: Some(msg),
                }
            }
        }
    } else {
        // 2. Unstructured text node materialization on an isolated per-node URI so updating or
        // deepening this node never supersedes or disturbs any other materialized nodes.
        let uri = format!("epistia://materialize/{target_layer}/{node_id}");
        let mut doc_md = String::new();
        if let Some(hint) = opts
            .context_hint
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            doc_md.push_str("> Scope context: ");
            doc_md.push_str(hint);
            doc_md.push_str("\n\n");
        }
        doc_md.push_str("# ");
        doc_md.push_str(node.label.trim());
        doc_md.push_str("\n\n");
        doc_md.push_str(node.body.trim());

        let ingest_opts = IngestOpts {
            layer: target_layer.to_string(),
            reference_date: opts.reference_date.clone(),
            language: opts.language.clone(),
            concurrency: 1,
            ..Default::default()
        };

        match update_document_with_progress(
            client,
            llm,
            &uri,
            &node.label,
            &doc_md,
            &ingest_opts,
            |_| {},
        )
        .await
        {
            Ok(irep) => {
                if !irep.errors.is_empty() && irep.units_succeeded == 0 && !irep.skipped_unchanged {
                    let msg = format!("node '{}' ({node_id}): {}", node.label, irep.errors.join("; "));
                    return SingleNodeOutcome {
                        node_id,
                        label: node.label,
                        status: "failed",
                        created: irep.nodes_created,
                        reused: irep.nodes_reused,
                        proposed_edge_ids: irep.proposed_edge_ids,
                        edges_confirmed_inline: 0,
                        error: Some(msg),
                    };
                }

                // Filter touched nodes to those living in `target_layer` (or newly created) so
                // provenance edges link extracted overlay knowledge back to the base source node.
                let mut prov_targets: Vec<String> = Vec::new();
                if !irep.touched_node_ids.is_empty() {
                    if let Ok(touched_nodes) = client
                        .store()
                        .nodes_by_ids(client.namespace(), &irep.touched_node_ids)
                        .await
                    {
                        for tn in touched_nodes {
                            if let Some(tid) = tn.id {
                                if tid != node_id && tn.layer == target_layer {
                                    prov_targets.push(tid);
                                }
                            }
                        }
                    }
                }
                if let Some(rel) = opts.provenance_relation.as_deref() {
                    if let Err(e) =
                        ensure_provenance_edges(client, rel, target_layer, &node_id, &prov_targets)
                            .await
                    {
                        return SingleNodeOutcome {
                            node_id,
                            label: node.label,
                            status: "failed",
                            created: irep.nodes_created,
                            reused: irep.nodes_reused,
                            proposed_edge_ids: irep.proposed_edge_ids,
                            edges_confirmed_inline: 0,
                            error: Some(format!("provenance edge error: {e}")),
                        };
                    }
                }

                let extracted_count = prov_targets.len().max(irep.nodes_created);
                if let Err(e) = mark_node_materialized(
                    client,
                    &node,
                    &node_id,
                    target_layer,
                    &content_hash,
                    extracted_count,
                    opts.promote_on_materialize,
                )
                .await
                {
                    return SingleNodeOutcome {
                        node_id,
                        label: node.label,
                        status: "failed",
                        created: irep.nodes_created,
                        reused: irep.nodes_reused,
                        proposed_edge_ids: irep.proposed_edge_ids,
                        edges_confirmed_inline: 0,
                        error: Some(format!("props update error: {e}")),
                    };
                }

                SingleNodeOutcome {
                    node_id,
                    label: node.label,
                    status: "materialized",
                    created: irep.nodes_created,
                    reused: irep.nodes_reused,
                    proposed_edge_ids: irep.proposed_edge_ids,
                    edges_confirmed_inline: 0,
                    error: None,
                }
            }
            Err(err) => {
                let msg = format!("node '{}' ({node_id}): {err}", node.label);
                SingleNodeOutcome {
                    node_id,
                    label: node.label,
                    status: "failed",
                    created: 0,
                    reused: 0,
                    proposed_edge_ids: Vec::new(),
                    edges_confirmed_inline: 0,
                    error: Some(msg),
                }
            }
        }
    }
}

/// Materialize a selection of source nodes (unstructured text and/or structured CSV/JSON/XML roots)
/// into `opts.target_layer` without progress callbacks.
///
/// Does **not** require running [`crate::triage::triage_nodes`] first — works directly for both
/// eager batch materialization and lazy on-demand deepening.
pub async fn materialize_nodes(
    client: &Epistia,
    llm: &dyn Llm,
    node_ids: &[String],
    opts: &MaterializeOpts,
) -> Result<MaterializeReport, String> {
    materialize_nodes_with_progress(client, llm, node_ids, opts, |_| {}).await
}

/// Same as [`materialize_nodes`], emitting [`MaterializeProgress`] after each skipped or processed node.
pub async fn materialize_nodes_with_progress<F>(
    client: &Epistia,
    llm: &dyn Llm,
    node_ids: &[String],
    opts: &MaterializeOpts,
    on_progress: F,
) -> Result<MaterializeReport, String>
where
    F: Fn(MaterializeProgress) + Send + Sync,
{
    let t0 = Instant::now();
    let ns = client.namespace().to_string();
    let target_layer =
        epistia::normalize_layer_name(&opts.target_layer).map_err(|e| e.to_string())?;

    let mut seen: HashSet<&str> = HashSet::new();
    let unique_ids: Vec<String> = node_ids
        .iter()
        .filter(|id| seen.insert(id.as_str()))
        .cloned()
        .collect();

    let mut report = MaterializeReport {
        nodes_requested: unique_ids.len(),
        ..Default::default()
    };
    if unique_ids.is_empty() {
        report.elapsed_ms = t0.elapsed().as_millis() as u64;
        return Ok(report);
    }

    let loaded = client
        .store()
        .nodes_by_ids(&ns, &unique_ids)
        .await
        .map_err(|e| e.to_string())?;
    let by_id: HashMap<String, Node> = loaded
        .into_iter()
        .filter_map(|n| n.id.clone().map(|id| (id, n)))
        .collect();

    let mut work_queue: Vec<(String, Node)> = Vec::new();
    let mut progress_idx = 0usize;
    let total = unique_ids.len();

    for id in &unique_ids {
        let Some(node) = by_id.get(id) else {
            report.nodes_failed += 1;
            report.errors.push(format!("source node '{id}' not found"));
            progress_idx += 1;
            on_progress(MaterializeProgress {
                index: progress_idx,
                total,
                node_id: id.clone(),
                label: String::new(),
                status: "failed".into(),
            });
            continue;
        };
        let content_hash = node_content_hash(&node.label, &node.body);
        if opts.skip_unchanged
            && is_already_materialized_for_layer(&node.props, &target_layer, &content_hash)
        {
            report.nodes_skipped_unchanged += 1;
            progress_idx += 1;
            on_progress(MaterializeProgress {
                index: progress_idx,
                total,
                node_id: id.clone(),
                label: node.label.clone(),
                status: "skipped_unchanged".into(),
            });
            continue;
        }
        work_queue.push((id.clone(), node.clone()));
    }

    // Execute materialization in bounded parallel waves of `opts.concurrency`.
    let conc = opts.concurrency.clamp(1, 16);
    let mut all_proposed_edge_ids: Vec<String> = Vec::new();
    let mut seen_edge_ids: HashSet<String> = HashSet::new();

    for wave in work_queue.chunks(conc) {
        let outcomes: Vec<SingleNodeOutcome> = if wave.len() == 1 {
            let (id, node) = &wave[0];
            vec![
                materialize_single_node(client, llm, id.clone(), node.clone(), &target_layer, opts)
                    .await,
            ]
        } else {
            let futs: Vec<
                std::pin::Pin<Box<dyn std::future::Future<Output = SingleNodeOutcome> + Send + '_>>,
            > = wave
                .iter()
                .map(|(id, node)| {
                    let f: std::pin::Pin<
                        Box<dyn std::future::Future<Output = SingleNodeOutcome> + Send + '_>,
                    > = Box::pin(materialize_single_node(
                        client,
                        llm,
                        id.clone(),
                        node.clone(),
                        &target_layer,
                        opts,
                    ));
                    f
                })
                .collect();
            crate::join_all_ordered(futs).await
        };

        for outcome in outcomes {
            progress_idx += 1;
            match outcome.status {
                "materialized" => report.nodes_materialized += 1,
                _ => report.nodes_failed += 1,
            }
            report.extracted_nodes_created += outcome.created;
            report.extracted_nodes_reused += outcome.reused;
            report.edges_confirmed += outcome.edges_confirmed_inline;
            for eid in outcome.proposed_edge_ids {
                if seen_edge_ids.insert(eid.clone()) {
                    all_proposed_edge_ids.push(eid);
                }
            }
            if let Some(err) = outcome.error {
                report.errors.push(err);
            }
            on_progress(MaterializeProgress {
                index: progress_idx,
                total,
                node_id: outcome.node_id,
                label: outcome.label,
                status: outcome.status.to_string(),
            });
        }
    }

    report.edges_proposed = all_proposed_edge_ids.len();

    // Surgical P1 entailment + P4 contradiction check ONLY on edges proposed by this run.
    if opts.entail && !all_proposed_edge_ids.is_empty() && client.judge_provider().is_some() {
        match verify_pending_with_concurrency(
            client,
            Some(&all_proposed_edge_ids),
            opts.check_contradictions,
            conc,
        )
        .await
        {
            Ok(vr) => {
                report.edges_confirmed += vr.confirmed;
                report.edges_rejected += vr.rejected;
                report.edges_uncertain += vr.proposed_flagged;
                report.contradictions_found += vr.contradictions_recorded;
            }
            Err(err) => {
                report
                    .errors
                    .push(format!("surgical entailment failed: {err}"));
            }
        }
    }

    // Optional incremental community summary refresh ONLY when at least 1 node was materialized.
    if opts.refresh_summaries && report.nodes_materialized > 0 {
        let sum_opts = SummaryBuildOpts::default();
        if let Err(err) = build_community_summaries(client, Some(llm), &sum_opts).await {
            report
                .errors
                .push(format!("community summary refresh failed: {err}"));
        }
    }

    report.elapsed_ms = t0.elapsed().as_millis() as u64;
    Ok(report)
}
