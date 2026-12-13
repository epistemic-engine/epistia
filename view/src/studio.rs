//! Epistia Studio Phase 3 services: full `epistia-ask` Q&A (with evidence subgraph
//! highlighting) and Maintenance / Graph Hygiene operations.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use epistia::{
    ClusterInduceOpts, Epistia, EdgeStatus, VariantLinkOpts, DEFAULT_CLUSTER_THRESHOLD,
    DEFAULT_TAG_THRESHOLD, DEFAULT_VARIANT_COSINE, DEFAULT_VARIANT_THRESHOLD,
};
use epistia_ask::{
    apply_plan_overrides, build_llm, execute_plan_with_opts, narrate, AskOpts, AskResult, Asker,
    ExecuteOpts, LlmConfig, QueryPlan,
};
use epistia_ingest::{
    build_community_summaries, build_llm as build_ingest_llm, materialize_nodes,
    verify_pending_with_concurrency, LlmConfig as IngestLlmConfig, MaterializeOpts,
    SummaryBuildOpts, DEFAULT_SUMMARIES_LAYER,
};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Debug, Deserialize)]
pub struct AskRequest {
    #[serde(default)]
    pub question: String,
    pub plan: Option<QueryPlan>,
    pub ns: Option<String>,
    /// "auto" (LLM router -> typed QueryPlan) | "evidence_pack" | "choice" | "list_matching" | "global_summary" | "atomic_claim" | "negated_claim"
    #[serde(default = "default_ask_mode")]
    pub mode: String,
    pub predicate_template: Option<String>,
    pub node_kind: Option<String>,
    pub margin: Option<f32>,
    pub as_of: Option<String>,
    pub known_at: Option<String>,
    pub layers: Option<Vec<String>>,
    #[serde(default)]
    pub narrate: bool,
    pub max_hops: Option<u8>,
    #[serde(default)]
    pub include_source_spans: bool,
    #[serde(default)]
    pub include_node_props: bool,
    #[serde(default)]
    pub surface_unmaterialized: bool,
    #[serde(default)]
    pub auto_materialize: bool,
    pub materialize_layer: Option<String>,
    pub max_auto_materialize: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct MaterializeRequest {
    pub ns: Option<String>,
    pub node_ids: Vec<String>,
    pub target_layer: Option<String>,
    pub reference_date: Option<String>,
    pub context_hint: Option<String>,
    pub entail: Option<bool>,
    #[serde(default)]
    pub refresh_summaries: bool,
}

fn default_ask_mode() -> String {
    "auto".to_string()
}

pub async fn run_materialize(
    epistia: &Epistia,
    core_path: Option<&Path>,
    ns: &str,
    req: MaterializeRequest,
) -> Result<Value, String> {
    if req.node_ids.is_empty() {
        return Err("node_ids must not be empty".into());
    }
    let target_layer = req
        .target_layer
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("knowledge")
        .to_string();
    let scoped = epistia.with_namespace(ns);
    let path_ref = core_path.unwrap_or_else(|| Path::new("epistia.db"));
    let (llm_cfg, fb_cfg, cooldown) =
        IngestLlmConfig::load_with_fallback(path_ref, epistia.active_profile());
    let llm = build_ingest_llm(llm_cfg, fb_cfg, cooldown)?;
    let opts = MaterializeOpts {
        target_layer: target_layer.clone(),
        reference_date: req.reference_date,
        context_hint: req.context_hint,
        entail: req.entail.unwrap_or(true),
        refresh_summaries: req.refresh_summaries,
        ..Default::default()
    };
    let report = materialize_nodes(&scoped, llm.as_ref(), &req.node_ids, &opts).await?;
    Ok(json!({
        "namespace": ns,
        "target_layer": target_layer,
        "report": report,
    }))
}

async fn probe_unmaterialized_candidates(
    scoped: &Epistia,
    res: &AskResult,
    query: &str,
    as_of: Option<&str>,
    layers: Option<&[String]>,
) -> Vec<Value> {
    if let Some(arr) = res
        .data
        .get("unmaterialized_candidates")
        .and_then(Value::as_array)
    {
        return arr.clone();
    }
    let q = query.trim();
    if q.is_empty() {
        return Vec::new();
    }
    let probe_plan = QueryPlan::EvidencePack {
        query: q.to_string(),
        mode: "fast".into(),
        node_kind: None,
        props: Vec::new(),
        top_k: Some(8),
        hops: Some(0),
        max_edges: Some(10),
        include_source_spans: false,
        max_spans_per_item: None,
        as_of: as_of.map(str::to_string),
        layers: layers.map(|l| l.to_vec()),
    };
    let Ok(probe) = execute_plan_with_opts(
        scoped,
        &probe_plan,
        &ExecuteOpts {
            surface_unmaterialized: true,
            ..Default::default()
        },
    )
    .await
    else {
        return Vec::new();
    };
    probe
        .data
        .get("unmaterialized_candidates")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
}

pub async fn run_ask(
    epistia: &Epistia,
    core_path: Option<&Path>,
    ns: &str,
    req: AskRequest,
) -> Result<Value, String> {
    let q = req.question.trim().to_string();
    if q.is_empty() && req.plan.is_none() {
        return Err("question or plan must not be empty".into());
    }
    let as_of = req
        .as_of
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let known_at = req
        .known_at
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let layers: Option<Vec<String>> = req
        .layers
        .map(|ls| {
            ls.into_iter()
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty());
    let scoped = Arc::new(epistia.with_namespace(ns));
    let surface = req.surface_unmaterialized || req.auto_materialize;
    let exec_opts = ExecuteOpts {
        margin: req.margin,
        known_at: known_at.clone(),
        include_source_spans: req.include_source_spans,
        max_spans_per_item: None,
        include_node_props: req.include_node_props,
        surface_unmaterialized: surface,
    };

    let mut res: AskResult = if let Some(mut plan) = req.plan {
        apply_plan_overrides(&mut plan, None, as_of.clone());
        plan.set_layers_if_unset(layers.clone());
        execute_plan_with_opts(&scoped, &plan, &exec_opts).await?
    } else {
        match req.mode.as_str() {
            "evidence_pack" => {
                let mut plan = QueryPlan::EvidencePack {
                    query: q.clone(),
                    mode: "fast".into(),
                    node_kind: req.node_kind.clone().filter(|s| !s.trim().is_empty()),
                    props: Vec::new(),
                    top_k: Some(12),
                    hops: Some(req.max_hops.unwrap_or(1).min(2)),
                    max_edges: Some(80),
                    include_source_spans: req.include_source_spans,
                    max_spans_per_item: None,
                    as_of: as_of.clone(),
                    layers: layers.clone(),
                };
                apply_plan_overrides(&mut plan, None, as_of.clone());
                execute_plan_with_opts(&scoped, &plan, &exec_opts).await?
            }
            "choice" => {
                let mut plan = QueryPlan::ChoiceQuestion {
                    query: q.clone(),
                    node_kind: req.node_kind.clone().filter(|s| !s.trim().is_empty()),
                    funnel: Some(25),
                    hops: Some(req.max_hops.unwrap_or(2).clamp(1, 4)),
                    as_of: as_of.clone(),
                    layers: layers.clone(),
                };
                apply_plan_overrides(&mut plan, None, as_of.clone());
                execute_plan_with_opts(&scoped, &plan, &exec_opts).await?
            }
            "list_matching" => {
                let template = req
                    .predicate_template
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && s.contains("{subject}"))
                    .map(String::from)
                    .unwrap_or_else(|| format!("{{subject}} is an answer to: {q}"));
                let mut plan = QueryPlan::ListMatching {
                    search_query: q.clone(),
                    predicate_template: template,
                    node_kind: req.node_kind.clone().filter(|s| !s.trim().is_empty()),
                    props: Vec::new(),
                    max_candidates: Some(24),
                    max_hops: Some(req.max_hops.unwrap_or(2).clamp(1, 3)),
                    as_of: as_of.clone(),
                    layers: layers.clone(),
                };
                apply_plan_overrides(&mut plan, None, as_of.clone());
                execute_plan_with_opts(&scoped, &plan, &exec_opts).await?
            }
            "atomic_claim" => {
                let mut plan = QueryPlan::AtomicClaim {
                    claim: q.clone(),
                    as_of: as_of.clone(),
                    layers: layers.clone(),
                };
                apply_plan_overrides(&mut plan, None, as_of.clone());
                execute_plan_with_opts(&scoped, &plan, &exec_opts).await?
            }
            "negated_claim" => {
                let mut plan = QueryPlan::NegatedClaim {
                    positive_claim: q.clone(),
                    as_of: as_of.clone(),
                    layers: layers.clone(),
                };
                apply_plan_overrides(&mut plan, None, as_of.clone());
                execute_plan_with_opts(&scoped, &plan, &exec_opts).await?
            }
            "global_summary" => {
                let mut plan = QueryPlan::GlobalSummary {
                    query: q.clone(),
                    summary_layer: Some(DEFAULT_SUMMARIES_LAYER.to_string()),
                    limit: Some(12),
                    as_of: as_of.clone(),
                    layers: layers.clone(),
                };
                apply_plan_overrides(&mut plan, None, as_of.clone());
                execute_plan_with_opts(&scoped, &plan, &exec_opts).await?
            }
            _ => {
                let (llm_cfg, fallback_cfg, cooldown) =
                    LlmConfig::load_with_fallback(core_path, epistia.active_profile());
                let llm = build_llm(llm_cfg, fallback_cfg, cooldown)?;
                let asker = Asker::new(Arc::clone(&scoped), Arc::from(llm));
                asker
                    .ask(
                        &q,
                        AskOpts {
                            margin: req.margin,
                            tag_threshold: None,
                            as_of: as_of.clone(),
                            layers: layers.clone(),
                            narrate: false, // narrate once after optional auto-materialization
                            include_source_spans: req.include_source_spans,
                            max_spans_per_item: None,
                            include_node_props: req.include_node_props,
                            surface_unmaterialized: surface,
                            ..Default::default()
                        },
                    )
                    .await?
            }
        }
    };

    let mut unmaterialized_candidates = if surface {
        probe_unmaterialized_candidates(&scoped, &res, &q, as_of.as_deref(), layers.as_deref())
            .await
    } else {
        Vec::new()
    };

    let mut auto_materialized: Option<Value> = None;
    if req.auto_materialize && !unmaterialized_candidates.is_empty() {
        let cap = req.max_auto_materialize.unwrap_or(3).clamp(1, 10);
        let cand_ids: Vec<String> = unmaterialized_candidates
            .iter()
            .filter_map(|c| c.get("node_id").and_then(Value::as_str).map(str::to_string))
            .take(cap)
            .collect();
        if !cand_ids.is_empty() {
            let target_layer = req
                .materialize_layer
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("knowledge")
                .to_string();
            let path_ref = core_path.unwrap_or_else(|| Path::new("epistia.db"));
            let (llm_cfg, fb_cfg, cooldown) =
                IngestLlmConfig::load_with_fallback(path_ref, epistia.active_profile());
            let ingest_llm = build_ingest_llm(llm_cfg, fb_cfg, cooldown)?;
            let mat_opts = MaterializeOpts {
                target_layer: target_layer.clone(),
                reference_date: as_of.clone(),
                ..Default::default()
            };
            let mat_report =
                materialize_nodes(&scoped, ingest_llm.as_ref(), &cand_ids, &mat_opts).await?;
            if mat_report.nodes_materialized > 0 {
                res = execute_plan_with_opts(&scoped, &res.plan, &exec_opts).await?;
                unmaterialized_candidates = probe_unmaterialized_candidates(
                    &scoped,
                    &res,
                    &q,
                    as_of.as_deref(),
                    layers.as_deref(),
                )
                .await;
            }
            auto_materialized = Some(json!({
                "node_ids": cand_ids,
                "target_layer": target_layer,
                "report": mat_report,
            }));
        }
    }

    if req.narrate && !q.is_empty() {
        let (llm_cfg, fallback_cfg, cooldown) =
            LlmConfig::load_with_fallback(core_path, epistia.active_profile());
        if let Ok(llm) = build_llm(llm_cfg, fallback_cfg, cooldown) {
            if let Ok(text) = narrate(llm.as_ref(), &q, &res).await {
                res.narration = Some(text);
            }
        }
    }

    let (elements, graph_nodes, graph_edges) = build_ask_evidence_graph(&scoped, ns, &res).await;
    let mut out = json!({
        "result": res,
        "elements": elements,
        "graph_nodes": graph_nodes,
        "graph_edges": graph_edges,
    });
    if surface {
        out["unmaterialized_candidates"] = Value::Array(unmaterialized_candidates);
    }
    if let Some(am) = auto_materialized {
        out["auto_materialized"] = am;
    }
    Ok(out)
}

fn collect_ids_from_value(v: &Value, winner_ids: &mut HashSet<String>, other_ids: &mut HashSet<String>) {
    if let Some(id) = v.pointer("/winner/id").and_then(Value::as_str) {
        if id != "none" {
            winner_ids.insert(id.to_string());
        }
    }
    if let Some(arr) = v.get("top_answers").and_then(Value::as_array) {
        for item in arr {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                if id != "none" {
                    other_ids.insert(id.to_string());
                }
            }
        }
    }
    if let Some(arr) = v.get("matches").and_then(Value::as_array) {
        for item in arr {
            if let Some(id) = item.get("node_id").and_then(Value::as_str) {
                winner_ids.insert(id.to_string());
            }
            if let Some(path) = item.get("bridge_path").and_then(Value::as_array) {
                for pid in path {
                    if let Some(s) = pid.as_str() {
                        other_ids.insert(s.to_string());
                    }
                }
            }
        }
    }
    if let Some(arr) = v.get("uncertain").and_then(Value::as_array) {
        for item in arr {
            if let Some(id) = item.get("node_id").and_then(Value::as_str) {
                other_ids.insert(id.to_string());
            }
        }
    }
    if let Some(arr) = v.get("nodes").and_then(Value::as_array) {
        for item in arr {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                other_ids.insert(id.to_string());
            }
        }
    }
    if let Some(arr) = v.get("groups").and_then(Value::as_array) {
        for g in arr {
            if let Some(tid) = g.get("target_id").and_then(Value::as_str) {
                winner_ids.insert(tid.to_string());
            }
            if let Some(srcs) = g.get("sources").and_then(Value::as_array) {
                for s in srcs {
                    if let Some(sid) = s.get("id").and_then(Value::as_str) {
                        other_ids.insert(sid.to_string());
                    }
                }
            }
        }
    }
    if let Some(arr) = v.get("summaries").and_then(Value::as_array) {
        for item in arr {
            if let Some(id) = item.get("node_id").and_then(Value::as_str) {
                if item.get("matched_query").and_then(Value::as_bool).unwrap_or(false) {
                    winner_ids.insert(id.to_string());
                } else {
                    other_ids.insert(id.to_string());
                }
            }
        }
    }
}

async fn build_ask_evidence_graph(c: &Epistia, ns: &str, res: &AskResult) -> (Value, usize, usize) {
    let mut winner_ids: HashSet<String> = HashSet::new();
    let mut other_ids: HashSet<String> = HashSet::new();

    collect_ids_from_value(&res.data, &mut winner_ids, &mut other_ids);
    for sc in &res.subject_checks {
        if sc.status == "supported" {
            winner_ids.insert(sc.node_id.clone());
        } else {
            other_ids.insert(sc.node_id.clone());
        }
    }
    for ce in &res.counterexamples {
        if let Some(id) = ce.get("node_id").and_then(Value::as_str) {
            winner_ids.insert(id.to_string());
        }
    }

    let mut seed_ids: HashSet<String> = winner_ids.union(&other_ids).cloned().collect();
    if seed_ids.is_empty() {
        return (json!({"nodes": [], "edges": []}), 0, 0);
    }

    // Load confirmed edges touching at least one seed node (cap to keep graph clean & legible)
    let mut edges_out: Vec<Value> = Vec::new();
    let mut extra_neighbors: HashSet<String> = HashSet::new();
    let mut deg: HashMap<String, usize> = HashMap::new();

    let all_edges = c
        .store()
        .resolved_edges(ns, &[epistia::EdgeStatus::Confirmed], None)
        .await
        .unwrap_or_default();
    let mut primary_edges = Vec::new();
    let mut one_hop_edges = Vec::new();
    for row in all_edges {
        let s_in = seed_ids.contains(&row.src);
        let d_in = seed_ids.contains(&row.dst);
        if s_in && d_in {
            primary_edges.push(row);
        } else if (winner_ids.contains(&row.src) || winner_ids.contains(&row.dst)) && one_hop_edges.len() < 36 {
            one_hop_edges.push(row);
        }
    }
    for e in primary_edges.into_iter().chain(one_hop_edges) {
        if !seed_ids.contains(&e.src) {
            extra_neighbors.insert(e.src.clone());
        }
        if !seed_ids.contains(&e.dst) {
            extra_neighbors.insert(e.dst.clone());
        }
        *deg.entry(e.src.clone()).or_insert(0) += 1;
        *deg.entry(e.dst.clone()).or_insert(0) += 1;
        edges_out.push(json!({"data": {
            "id": e.id, "source": e.src, "target": e.dst,
            "rel_id": e.rel_id, "weight": e.weight, "judge_p": e.judge_p, "status": e.status,
            "relation": e.rel_label, "rel_body": e.rel_body,
            "valid_from": e.valid_from, "valid_until": e.valid_until,
        }}));
    }

    seed_ids.extend(extra_neighbors);
    let all_ids: Vec<String> = seed_ids.into_iter().collect();
    let nodes = c.store().nodes_by_ids(ns, &all_ids).await.unwrap_or_default();
    let nodes_out: Vec<Value> = nodes
        .into_iter()
        .map(|n| {
            let id = n.id.clone().unwrap_or_default();
            let is_win = winner_ids.contains(&id);
            let is_other = other_ids.contains(&id);
            json!({"data": {
                "id": id,
                "label": n.label,
                "kind": n.kind,
                "body": n.body,
                "degree": deg.get(&id).copied().unwrap_or(1),
                "winner": is_win,
                "root": false,
                "pruned": !is_win && !is_other,
            }})
        })
        .collect();

    let nc = nodes_out.len();
    let ec = edges_out.len();
    (json!({"nodes": nodes_out, "edges": edges_out}), nc, ec)
}

// -- Maintenance & Graph Hygiene ---------------------------------------------

pub async fn maintenance_health(c: &Epistia, ns: &str) -> Value {
    let st = c.store().namespace_stats(ns).await.unwrap_or_default();
    json!({
        "namespace": ns,
        "content_nodes": st.content_nodes,
        "relation_nodes": st.relation_nodes,
        "label_tags": st.label_tags,
        "untagged_relations": st.untagged_relations,
        "confirmed_edges": st.confirmed_edges,
        "proposed_edges": st.proposed_edges,
        "unjudged_edges": st.unjudged_edges,
        "rejected_edges": st.rejected_edges,
        "superseded_edges": st.superseded_edges,
        "open_contradictions": st.open_contradictions,
        "variant_links": st.variant_links,
        "decisions": st.decisions,
    })
}

pub async fn list_contradictions(c: &Epistia, ns: &str) -> Value {
    let items: Vec<Value> = c
        .store()
        .open_contradictions(ns)
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|ct| {
            json!({
                "id": ct.id,
                "judge_p": ct.judge_p,
                "decision_id": ct.decision_id,
                "created_at": ct.created_at,
                "edge_a": {
                    "id": ct.edge_a.id,
                    "src_label": ct.edge_a.src_label,
                    "relation": ct.edge_a.rel_label,
                    "dst_label": ct.edge_a.dst_label,
                    "status": ct.edge_a.status,
                    "judge_p": ct.edge_a.judge_p,
                },
                "edge_b": {
                    "id": ct.edge_b.id,
                    "src_label": ct.edge_b.src_label,
                    "relation": ct.edge_b.rel_label,
                    "dst_label": ct.edge_b.dst_label,
                    "status": ct.edge_b.status,
                    "judge_p": ct.edge_b.judge_p,
                },
            })
        })
        .collect();
    json!({ "contradictions": items })
}

#[derive(Debug, Deserialize)]
pub struct ResolveContradictionReq {
    pub ns: Option<String>,
    pub winner_edge_id: Option<String>,
    pub loser_status: Option<String>,
    pub reason: Option<String>,
}

pub async fn resolve_contradiction(
    c: &Epistia,
    ns: &str,
    cid: &str,
    req: ResolveContradictionReq,
) -> Result<Value, String> {
    let scoped = c.with_namespace(ns);
    let loser = match req.loser_status.as_deref() {
        Some("rejected") => EdgeStatus::Rejected,
        _ => EdgeStatus::Superseded,
    };
    let (id, outcome) = scoped
        .resolve_contradiction(
            cid,
            req.winner_edge_id.as_deref(),
            loser,
            req.reason.as_deref(),
        )
        .await
        .map_err(|e| e.to_string())?;
    Ok(json!({ "id": id, "outcome": outcome }))
}

#[derive(Debug, Deserialize)]
pub struct LinkVariantsReq {
    pub ns: Option<String>,
    #[serde(default)]
    pub dry_run: bool,
    pub threshold: Option<f32>,
    pub cosine_threshold: Option<f32>,
}

pub async fn run_link_variants(
    c: &Epistia,
    ns: &str,
    req: LinkVariantsReq,
) -> Result<Value, String> {
    let scoped = c.with_namespace(ns);
    let rep = scoped
        .link_entity_variants(&VariantLinkOpts {
            threshold: req.threshold.unwrap_or(DEFAULT_VARIANT_THRESHOLD).clamp(0.5, 0.99),
            cosine_threshold: req
                .cosine_threshold
                .unwrap_or(DEFAULT_VARIANT_COSINE)
                .clamp(0.3, 0.99),
            dry_run: req.dry_run,
            ..Default::default()
        })
        .await
        .map_err(|e| e.to_string())?;
    serde_json::to_value(rep).map_err(|e| e.to_string())
}

#[derive(Debug, Deserialize)]
pub struct ClusterRelationsReq {
    pub ns: Option<String>,
    pub cosine_threshold: Option<f32>,
    pub tag_threshold: Option<f32>,
}

pub async fn run_cluster_relations(
    c: &Epistia,
    ns: &str,
    req: ClusterRelationsReq,
) -> Result<Value, String> {
    let scoped = c.with_namespace(ns);
    let rep = scoped
        .cluster_and_induce_relations(&ClusterInduceOpts {
            cluster_threshold: req
                .cosine_threshold
                .unwrap_or(DEFAULT_CLUSTER_THRESHOLD)
                .clamp(0.3, 0.99),
            tag_threshold: Some(
                req.tag_threshold
                    .unwrap_or(DEFAULT_TAG_THRESHOLD)
                    .clamp(0.5, 0.99),
            ),
            ..Default::default()
        })
        .await
        .map_err(|e| e.to_string())?;
    serde_json::to_value(rep).map_err(|e| e.to_string())
}

#[derive(Debug, Deserialize)]
pub struct EntailPendingReq {
    pub ns: Option<String>,
    #[serde(default)]
    pub check_contradictions: bool,
    #[serde(default = "default_conc")]
    pub concurrency: usize,
}

fn default_conc() -> usize {
    2
}

pub async fn run_entail_pending(
    c: &Epistia,
    ns: &str,
    req: EntailPendingReq,
) -> Result<Value, String> {
    let scoped = c.with_namespace(ns);
    let rep = verify_pending_with_concurrency(
        &scoped,
        None,
        req.check_contradictions,
        req.concurrency.clamp(1, 6),
    )
    .await?;
    serde_json::to_value(rep).map_err(|e| e.to_string())
}

#[derive(Debug, Deserialize)]
pub struct BuildSummariesReq {
    pub ns: Option<String>,
    pub source_layers: Option<Vec<String>>,
    pub target_layer: Option<String>,
    pub min_community_size: Option<usize>,
    pub max_community_size: Option<usize>,
    pub resolution: Option<f64>,
    #[serde(default)]
    pub include_tentative: bool,
    #[serde(default = "default_true_studio")]
    pub build_hierarchy: bool,
    #[serde(default = "default_true_studio")]
    pub incremental: bool,
    #[serde(default = "default_true_studio")]
    pub verify_faithfulness: bool,
    /// Optional explicit concurrency (`None` or `0` = auto: 1 for local, 4 for non-local/cloud).
    pub concurrency: Option<usize>,
    #[serde(default = "default_true_studio")]
    pub use_llm: bool,
}

fn default_true_studio() -> bool {
    true
}

pub async fn run_build_summaries(
    c: &Epistia,
    core_path: Option<&Path>,
    ns: &str,
    req: BuildSummariesReq,
) -> Result<Value, String> {
    let scoped = c.with_namespace(ns);
    let llm: Option<Box<dyn epistia_ingest::Llm>> = if req.use_llm {
        let db_path = core_path.unwrap_or_else(|| Path::new("epistia.db"));
        let (llm_cfg, fallback_cfg, cooldown) =
            IngestLlmConfig::load_with_fallback(db_path, c.active_profile());
        build_ingest_llm(llm_cfg, fallback_cfg, cooldown).ok()
    } else {
        None
    };

    let mut opts = SummaryBuildOpts::default();
    if let Some(src) = req.source_layers {
        let cleaned: Vec<String> = src
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if !cleaned.is_empty() {
            opts.source_layers = cleaned;
        }
    }
    if let Some(tl) = req.target_layer.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        opts.target_layer = tl.to_string();
    }
    if let Some(ms) = req.min_community_size {
        opts.min_community_size = ms.clamp(2, 50);
    }
    if let Some(mx) = req.max_community_size {
        opts.max_community_size = if mx == 0 { 0 } else { mx.clamp(5, 500) };
    }
    if let Some(res) = req.resolution {
        opts.resolution = res.clamp(0.1, 10.0);
    }
    opts.include_tentative = req.include_tentative;
    opts.build_hierarchy = req.build_hierarchy;
    opts.incremental = req.incremental;
    opts.verify_faithfulness = req.verify_faithfulness;
    opts.concurrency = req.concurrency.filter(|&n| n >= 1).map(|n| n.clamp(1, 8));

    let rep = build_community_summaries(&scoped, llm.as_deref(), &opts).await?;
    serde_json::to_value(rep).map_err(|e| e.to_string())
}
