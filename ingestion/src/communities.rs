//! Verified Hierarchical Community Summaries Overlay Layer (`summaries`) builder.
//!
//! Runs pure-Rust Hierarchical Louvain modularity clustering (`epistia::detect_communities`)
//! over selected source layers (default `["base"]`), generates grounded Level-0 micro
//! summaries and Level-1 macro theme summaries via the configured LLM (with deterministic
//! extractive fallback), verifies every generated summary sentence against the underlying
//! community facts via a C1-batched Kev P1 Faithfulness Gate, and persists them incrementally
//! (fingerprint-matched by node `slug`, reusing unchanged communities with 0 LLM & 0 Kev calls)
//! on a dedicated, toggleable overlay layer (`summaries`, marked `readonly = true` after build).

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use epistia::{
    format_summary_body, parse_summary_meta, summary_slug, Answer, AnswerValue, CommunityOpts,
    Epistia, DetectedCommunity, Edge, EdgeStatus, LayerMeta, MacroCommunity, Node, Questions,
    ReasonOpts, DEFAULT_LAYER,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::llm::Llm;

/// Default overlay layer name for community summaries.
pub const DEFAULT_SUMMARIES_LAYER: &str = "summaries";

/// Options for building or incrementally refreshing the community summaries overlay layer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SummaryBuildOpts {
    /// Source layers to cluster (default `["base"]`). `target_layer` is always excluded.
    pub source_layers: Vec<String>,
    /// Target overlay layer for `kind = 'summary'` nodes and `summarizes` edges (default `"summaries"`).
    /// Cannot be `"base"`.
    pub target_layer: String,
    /// Minimum nodes required per Level-0 community (default `3`).
    pub min_community_size: usize,
    /// Soft maximum Level-0 community size before recursive subdivision (default `35`; `0` disables).
    pub max_community_size: usize,
    /// Louvain resolution parameter `gamma` (default `1.0`).
    pub resolution: f64,
    /// Include tentative judged edges (`judge_p >= 0.45`) during clustering (default `false`).
    pub include_tentative: bool,
    /// Build Level-1 macro theme summaries linking Level-0 sub-communities (default `true`).
    pub build_hierarchy: bool,
    /// Reuse existing summary nodes whose community fingerprint is unchanged (0 LLM & 0 Kev; default `true`).
    pub incremental: bool,
    /// Run C1-batched Kev P1 Faithfulness Gate on newly generated summaries when a judge is configured (default `true`).
    pub verify_faithfulness: bool,
    /// Maximum number of Level-0 communities to summarize (default `40`).
    pub max_communities: usize,
    /// Maximum member nodes linked per Level-0 summary node via cross-layer `summarizes` edges (default `50`).
    pub max_links_per_community: usize,
    /// Bounded parallel waves for LLM synthesis + Kev faithfulness verification.
    /// `None` (default) = auto-detect from LLM endpoint (`1` for local/LAN servers, `4` for cloud/non-local APIs).
    pub concurrency: Option<usize>,
    /// Lock the target layer as `readonly = true` in `layer_meta` once built (default `true`).
    pub mark_readonly: bool,
}

impl Default for SummaryBuildOpts {
    fn default() -> Self {
        Self {
            source_layers: vec![DEFAULT_LAYER.to_string()],
            target_layer: DEFAULT_SUMMARIES_LAYER.to_string(),
            min_community_size: 3,
            max_community_size: 35,
            resolution: 1.0,
            include_tentative: false,
            build_hierarchy: true,
            incremental: true,
            verify_faithfulness: true,
            max_communities: 40,
            max_links_per_community: 50,
            concurrency: None,
            mark_readonly: true,
        }
    }
}

/// One materialized community summary (Level 0 micro cluster or Level 1 macro theme).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommunitySummaryEntry {
    pub level: u8,
    pub community_id: usize,
    pub fingerprint: String,
    pub node_id: String,
    pub title: String,
    pub summary: String,
    pub member_count: usize,
    pub internal_edges: usize,
    pub top_hubs: Vec<String>,
    pub used_llm: bool,
    pub reused: bool,
    pub faithfulness_p: Option<f32>,
    pub decision_id: Option<String>,
    pub sentences_pruned: usize,
}

/// Report returned by [`build_community_summaries`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SummaryBuildReport {
    pub target_layer: String,
    pub source_layers: Vec<String>,
    pub nodes_analyzed: usize,
    pub edges_analyzed: usize,
    pub modularity: f64,
    pub communities_detected: usize,
    pub macro_communities_detected: usize,
    pub summaries_created: usize,
    pub level0_created: usize,
    pub level1_created: usize,
    pub summaries_reused: usize,
    pub links_created: usize,
    pub previous_nodes_deleted: usize,
    pub kev_checks: usize,
    pub sentences_pruned: usize,
    pub avg_faithfulness_p: Option<f32>,
    pub concurrency_used: usize,
    pub duration_ms: u64,
    pub summaries: Vec<CommunitySummaryEntry>,
}

const SUMMARY_SYSTEM_PROMPT: &str = "\
You are a precise knowledge-graph analyst generating a high-level thematic summary for one detected graph community.
Ground every sentence strictly in the provided entities and verified triples — do NOT invent facts, generalizations, metrics, or claims not present in the input.
If a fact is tagged [tentative], hedge it honestly instead of stating it as certain.
Write in the same language as the community's entities/facts.
Return ONLY valid JSON with exact keys:
{\"title\": \"<concise 3-8 word thematic title>\", \"summary\": \"<clear 2-4 sentence synthesis of the core theme, key entities, and main relationships>\"}";

const MACRO_SUMMARY_SYSTEM_PROMPT: &str = "\
You are a knowledge-graph analyst synthesizing a Level-1 macro theme from several verified Level-0 community summaries.
Stay strictly concrete and factual: explicitly name the key systems, methods, benchmarks, and concrete findings reported in the child summaries rather than vague overarching generalizations. Every single sentence MUST be directly verifiable from the provided child summaries.
Write in the same language as the child summaries.
Return ONLY valid JSON with exact keys:
{\"title\": \"<concise 3-8 word macro theme title>\", \"summary\": \"<clear 2-4 concrete sentences summarizing the sub-communities and their verified findings>\"}";

/// Detect communities (and optional Level-1 macro themes) on `opts.source_layers`,
/// build or incrementally refresh `opts.target_layer`, run Kev P1 faithfulness verification
/// on newly synthesized summaries, persist `kind = 'summary'` nodes + `summarizes` edges,
/// and mark the layer readonly.
pub async fn build_community_summaries(
    c: &Epistia,
    llm: Option<&dyn Llm>,
    opts: &SummaryBuildOpts,
) -> Result<SummaryBuildReport, String> {
    let t0 = Instant::now();
    let target_layer = epistia::normalize_layer_name(&opts.target_layer).map_err(|e| e.to_string())?;
    if target_layer == DEFAULT_LAYER {
        return Err(
            "target_layer cannot be 'base' (community summaries must live on an overlay layer)"
                .into(),
        );
    }

    let mut source_layers: Vec<String> = Vec::new();
    for raw in &opts.source_layers {
        let norm = epistia::normalize_layer_name(raw).map_err(|e| e.to_string())?;
        if norm != target_layer && !source_layers.contains(&norm) {
            source_layers.push(norm);
        }
    }
    if source_layers.is_empty() {
        source_layers.push(DEFAULT_LAYER.to_string());
    }

    // 1. Pure-Rust Hierarchical Louvain clustering over source layers.
    let comm_opts = CommunityOpts {
        layers: Some(source_layers.clone()),
        include_tentative: opts.include_tentative,
        min_community_size: opts.min_community_size.max(2),
        max_community_size: opts.max_community_size,
        resolution: opts.resolution,
        build_hierarchy: opts.build_hierarchy,
        ..CommunityOpts::default()
    };
    let det = c
        .detect_communities(&comm_opts)
        .await
        .map_err(|e| e.to_string())?;

    let ns = c.namespace();

    // 2. Temporarily unlock target layer if previously marked readonly.
    let existing_meta = c
        .store()
        .list_layers(ns)
        .await
        .map_err(|e| e.to_string())?
        .into_iter()
        .find(|l| l.name == target_layer);
    if existing_meta.as_ref().is_some_and(|l| l.readonly) {
        c.store()
            .upsert_layer(
                ns,
                LayerMeta {
                    name: target_layer.clone(),
                    label: existing_meta.as_ref().map(|m| m.label.clone()),
                    color: existing_meta.as_ref().and_then(|m| m.color.clone()),
                    description: existing_meta.as_ref().and_then(|m| m.description.clone()),
                    readonly: false,
                    source_ref: existing_meta.as_ref().and_then(|m| m.source_ref.clone()),
                    sort_order: existing_meta.as_ref().map(|m| m.sort_order).unwrap_or(50),
                },
            )
            .await
            .map_err(|e| e.to_string())?;
    }

    let max_comms = opts.max_communities.clamp(1, 200);
    let active_l0: Vec<&DetectedCommunity> = det.communities.iter().take(max_comms).collect();
    let active_l0_ids: HashSet<usize> = active_l0.iter().map(|c0| c0.id).collect();
    let active_l1: Vec<&MacroCommunity> = if opts.build_hierarchy {
        det.macro_communities
            .iter()
            .filter(|m| m.child_community_ids.iter().any(|id| active_l0_ids.contains(id)))
            .take(12)
            .collect()
    } else {
        Vec::new()
    };

    // 3. Incremental diff OR full wipe of `target_layer`.
    let mut existing_by_slug: HashMap<String, Node> = HashMap::new();
    let mut previous_nodes_deleted = 0usize;

    if !opts.incremental || active_l0.is_empty() {
        let (deleted, _) = c
            .store()
            .delete_layer(ns, &target_layer)
            .await
            .map_err(|e| e.to_string())?;
        previous_nodes_deleted = deleted;
    } else {
        let mut desired_slugs: HashSet<String> = HashSet::new();
        for comm in &active_l0 {
            desired_slugs.insert(summary_slug(0, &comm.fingerprint));
        }
        for mc in &active_l1 {
            desired_slugs.insert(summary_slug(1, &mc.fingerprint));
        }

        let existing_nodes = c
            .store()
            .list_nodes_in_layer(ns, &target_layer, Some("summary"), 1000)
            .await
            .map_err(|e| e.to_string())?;
        for node in existing_nodes {
            let keep = node
                .slug
                .as_deref()
                .is_some_and(|sl| desired_slugs.contains(sl));
            if keep {
                if let Some(sl) = node.slug.clone() {
                    existing_by_slug.insert(sl, node);
                }
            } else if let Some(nid) = node.id.as_deref() {
                c.delete_node(nid).await.map_err(|e| e.to_string())?;
                previous_nodes_deleted += 1;
            }
        }
    }

    if active_l0.is_empty() {
        return Ok(SummaryBuildReport {
            target_layer,
            source_layers,
            nodes_analyzed: det.nodes_analyzed,
            edges_analyzed: det.edges_analyzed,
            modularity: det.modularity,
            communities_detected: 0,
            macro_communities_detected: 0,
            previous_nodes_deleted,
            duration_ms: t0.elapsed().as_millis() as u64,
            ..Default::default()
        });
    }

    // 4. Ensure canonical `summarizes` relation exists on `base` (shared vocabulary).
    let summarizes_rel_id = match c
        .store()
        .find_relation_by_label(ns, "summarizes")
        .await
        .map_err(|e| e.to_string())?
    {
        Some(id) => id,
        None => c
            .relation(
                "summarizes",
                "High-level community summary covering a member entity or sub-community.",
            )
            .await
            .map_err(|e| e.to_string())?,
    };

    let max_links = opts.max_links_per_community.clamp(1, 500);
    let use_kev = opts.verify_faithfulness && c.judge_provider().is_some();
    let eff_conc = opts
        .concurrency
        .unwrap_or_else(|| llm.map(|l| l.recommended_concurrency()).unwrap_or(1))
        .clamp(1, 8);

    let mut entries: Vec<CommunitySummaryEntry> = Vec::new();
    let mut c0_entries_by_id: HashMap<usize, CommunitySummaryEntry> = HashMap::new();
    let mut level0_created = 0usize;
    let mut level1_created = 0usize;
    let mut summaries_reused = 0usize;
    let mut links_created = 0usize;
    let mut kev_checks = 0usize;
    let mut total_sentences_pruned = 0usize;

    // 5. Partition Level-0 communities into reused vs dirty (to synthesize in bounded parallel waves).
    let mut l0_to_build: Vec<(&DetectedCommunity, String)> = Vec::new();
    for comm in &active_l0 {
        let slug = summary_slug(0, &comm.fingerprint);
        if let Some(existing) = existing_by_slug.get(&slug) {
            let meta =
                parse_summary_meta(&existing.body, existing.slug.as_deref(), existing.confidence);
            let entry = CommunitySummaryEntry {
                level: 0,
                community_id: comm.id,
                fingerprint: comm.fingerprint.clone(),
                node_id: existing.id.clone().unwrap_or_default(),
                title: existing.label.clone(),
                summary: meta.clean_summary,
                member_count: comm.member_ids.len(),
                internal_edges: comm.internal_edges,
                top_hubs: comm.top_hubs.clone(),
                used_llm: false,
                reused: true,
                faithfulness_p: meta.faithfulness_p,
                decision_id: meta.decision_id,
                sentences_pruned: 0,
            };
            summaries_reused += 1;
            c0_entries_by_id.insert(comm.id, entry.clone());
            entries.push(entry);
        } else {
            l0_to_build.push((comm, slug));
        }
    }

    // Synthesize & Kev-verify Level-0 communities in bounded parallel waves (`eff_conc`),
    // then persist sequentially in deterministic order so SQLite writes never contend.
    for wave in l0_to_build.chunks(eff_conc) {
        let wave_results: Vec<SynthesizedSummary> = if wave.len() == 1 {
            let (comm, _) = wave[0];
            vec![synth_and_verify_l0(c, llm, comm, use_kev).await]
        } else {
            let futs = wave
                .iter()
                .map(|(comm, _)| {
                    Box::pin(synth_and_verify_l0(c, llm, comm, use_kev))
                        as std::pin::Pin<
                            Box<dyn std::future::Future<Output = SynthesizedSummary> + Send + '_>,
                        >
                })
                .collect();
            crate::join_all_ordered(futs).await
        };

        for ((comm, slug), syn) in wave.iter().zip(wave_results) {
            kev_checks += syn.kev_calls;
            total_sentences_pruned += syn.sentences_pruned;

            let full_body = format_summary_body(
                &syn.summary,
                0,
                comm.id,
                comm.member_ids.len(),
                comm.internal_edges,
                syn.faithfulness_p,
                syn.decision_id.as_deref(),
                &comm.top_hubs,
            );

            let mut summary_node = Node::new("summary", &syn.title, &full_body).layer(&target_layer);
            summary_node.slug = Some(slug.clone());
            summary_node.confidence =
                syn.faithfulness_p.unwrap_or(if syn.used_llm { 0.85 } else { 0.75 }) as f64;
            let summary_node_id = c
                .add_node(summary_node)
                .await
                .map_err(|e| e.to_string())?;

            for member_id in comm.member_ids.iter().take(max_links) {
                let mut edge =
                    Edge::proposed(&summary_node_id, &summarizes_rel_id, member_id)
                        .layer(&target_layer);
                edge.status = EdgeStatus::Confirmed;
                edge.evidence = Some(
                    json!({
                        "generated": {
                            "kind": "louvain_community_summary",
                            "level": 0,
                            "community_id": comm.id,
                            "fingerprint": comm.fingerprint,
                            "member_count": comm.member_ids.len(),
                            "internal_edges": comm.internal_edges,
                            "faithfulness_p": syn.faithfulness_p,
                            "decision_id": syn.decision_id,
                        }
                    })
                    .to_string(),
                );
                c.add_edge(edge).await.map_err(|e| e.to_string())?;
                links_created += 1;
            }

            level0_created += 1;
            let entry = CommunitySummaryEntry {
                level: 0,
                community_id: comm.id,
                fingerprint: comm.fingerprint.clone(),
                node_id: summary_node_id,
                title: syn.title,
                summary: syn.summary,
                member_count: comm.member_ids.len(),
                internal_edges: comm.internal_edges,
                top_hubs: comm.top_hubs.clone(),
                used_llm: syn.used_llm,
                reused: false,
                faithfulness_p: syn.faithfulness_p,
                decision_id: syn.decision_id,
                sentences_pruned: syn.sentences_pruned,
            };
            c0_entries_by_id.insert(comm.id, entry.clone());
            entries.push(entry);
        }
    }
    entries.sort_by_key(|e| e.community_id);

    // 6. Materialize (or incrementally reuse) Level-1 Macro Theme summaries in bounded parallel waves.
    let mut l1_entries: Vec<CommunitySummaryEntry> = Vec::new();
    let mut l1_to_build: Vec<(&MacroCommunity, String, Vec<CommunitySummaryEntry>)> = Vec::new();
    for mc in &active_l1 {
        let children: Vec<CommunitySummaryEntry> = mc
            .child_community_ids
            .iter()
            .filter_map(|cid| c0_entries_by_id.get(cid).cloned())
            .collect();
        if children.is_empty() {
            continue;
        }

        let slug = summary_slug(1, &mc.fingerprint);
        if let Some(existing) = existing_by_slug.get(&slug) {
            let meta =
                parse_summary_meta(&existing.body, existing.slug.as_deref(), existing.confidence);
            summaries_reused += 1;
            l1_entries.push(CommunitySummaryEntry {
                level: 1,
                community_id: mc.id,
                fingerprint: mc.fingerprint.clone(),
                node_id: existing.id.clone().unwrap_or_default(),
                title: existing.label.clone(),
                summary: meta.clean_summary,
                member_count: mc.total_members,
                internal_edges: mc.total_internal_edges,
                top_hubs: mc.top_hubs.clone(),
                used_llm: false,
                reused: true,
                faithfulness_p: meta.faithfulness_p,
                decision_id: meta.decision_id,
                sentences_pruned: 0,
            });
        } else {
            l1_to_build.push((mc, slug, children));
        }
    }

    for wave in l1_to_build.chunks(eff_conc) {
        let wave_results: Vec<SynthesizedSummary> = if wave.len() == 1 {
            let (mc, _, children) = &wave[0];
            vec![synth_and_verify_l1(c, llm, mc, children, use_kev).await]
        } else {
            let futs = wave
                .iter()
                .map(|(mc, _, children)| {
                    Box::pin(synth_and_verify_l1(c, llm, mc, children, use_kev))
                        as std::pin::Pin<
                            Box<dyn std::future::Future<Output = SynthesizedSummary> + Send + '_>,
                        >
                })
                .collect();
            crate::join_all_ordered(futs).await
        };

        for ((mc, slug, children), syn) in wave.iter().zip(wave_results) {
            kev_checks += syn.kev_calls;
            total_sentences_pruned += syn.sentences_pruned;

            let full_body = format_summary_body(
                &syn.summary,
                1,
                mc.id,
                mc.total_members,
                mc.total_internal_edges,
                syn.faithfulness_p,
                syn.decision_id.as_deref(),
                &mc.top_hubs,
            );

            let mut macro_node = Node::new("summary", &syn.title, &full_body).layer(&target_layer);
            macro_node.slug = Some(slug.clone());
            macro_node.confidence =
                syn.faithfulness_p.unwrap_or(if syn.used_llm { 0.85 } else { 0.75 }) as f64;
            let macro_node_id = c
                .add_node(macro_node)
                .await
                .map_err(|e| e.to_string())?;

            for ch in children {
                let mut edge = Edge::proposed(&macro_node_id, &summarizes_rel_id, &ch.node_id)
                    .layer(&target_layer);
                edge.status = EdgeStatus::Confirmed;
                edge.evidence = Some(
                    json!({
                        "generated": {
                            "kind": "louvain_macro_summary",
                            "level": 1,
                            "macro_id": mc.id,
                            "child_community_id": ch.community_id,
                            "fingerprint": mc.fingerprint,
                            "faithfulness_p": syn.faithfulness_p,
                            "decision_id": syn.decision_id,
                        }
                    })
                    .to_string(),
                );
                c.add_edge(edge).await.map_err(|e| e.to_string())?;
                links_created += 1;
            }

            level1_created += 1;
            l1_entries.push(CommunitySummaryEntry {
                level: 1,
                community_id: mc.id,
                fingerprint: mc.fingerprint.clone(),
                node_id: macro_node_id,
                title: syn.title,
                summary: syn.summary,
                member_count: mc.total_members,
                internal_edges: mc.total_internal_edges,
                top_hubs: mc.top_hubs.clone(),
                used_llm: syn.used_llm,
                reused: false,
                faithfulness_p: syn.faithfulness_p,
                decision_id: syn.decision_id,
                sentences_pruned: syn.sentences_pruned,
            });
        }
    }
    l1_entries.sort_by_key(|e| e.community_id);

    // Put Level-1 macro themes first, then Level-0 sub-communities in the returned report.
    let mut all_entries = l1_entries;
    all_entries.extend(entries);

    let faith_vals: Vec<f32> = all_entries.iter().filter_map(|e| e.faithfulness_p).collect();
    let avg_faithfulness_p = if faith_vals.is_empty() {
        None
    } else {
        Some(faith_vals.iter().sum::<f32>() / faith_vals.len() as f32)
    };

    let l1_total = all_entries.iter().filter(|e| e.level == 1).count();
    let l0_total = all_entries.iter().filter(|e| e.level == 0).count();
    let faith_note = avg_faithfulness_p
        .map(|f| format!(", Kev faithfulness={f:.2}"))
        .unwrap_or_default();

    // 7. Register rich `layer_meta` and lock `readonly` if requested.
    c.store()
        .upsert_layer(
            ns,
            LayerMeta {
                name: target_layer.clone(),
                label: Some("Community Summaries".into()),
                color: Some("#10b981".into()),
                description: Some(format!(
                    "Hierarchical Louvain summaries over [{}] ({} L1 themes, {} L0 clusters, Q={:.3}{})",
                    source_layers.join(", "),
                    l1_total,
                    l0_total,
                    det.modularity,
                    faith_note,
                )),
                readonly: opts.mark_readonly,
                source_ref: Some(format!("louvain-hier:{}", source_layers.join(","))),
                sort_order: 50,
            },
        )
        .await
        .map_err(|e| e.to_string())?;

    Ok(SummaryBuildReport {
        target_layer,
        source_layers,
        nodes_analyzed: det.nodes_analyzed,
        edges_analyzed: det.edges_analyzed,
        modularity: det.modularity,
        communities_detected: det.communities.len(),
        macro_communities_detected: det.macro_communities.len(),
        summaries_created: level0_created + level1_created,
        level0_created,
        level1_created,
        summaries_reused,
        links_created,
        previous_nodes_deleted,
        kev_checks,
        sentences_pruned: total_sentences_pruned,
        avg_faithfulness_p,
        concurrency_used: eff_conc,
        duration_ms: t0.elapsed().as_millis() as u64,
        summaries: all_entries,
    })
}

struct SynthesizedSummary {
    title: String,
    summary: String,
    used_llm: bool,
    faithfulness_p: Option<f32>,
    decision_id: Option<String>,
    sentences_pruned: usize,
    kev_calls: usize,
}

async fn synth_and_verify_l0(
    c: &Epistia,
    llm: Option<&dyn Llm>,
    comm: &DetectedCommunity,
    use_kev: bool,
) -> SynthesizedSummary {
    let (mut title, mut summary, used_llm) = summarize_one_community(llm, comm).await;
    let mut faithfulness_p: Option<f32> = None;
    let mut decision_id: Option<String> = None;
    let mut sentences_pruned = 0usize;
    let mut kev_calls = 0usize;

    if use_kev {
        let state = build_community_kev_state(comm);
        let outcome = verify_summary_faithfulness(
            c,
            llm,
            &state,
            SUMMARY_SYSTEM_PROMPT,
            &build_community_prompt(comm),
            &title,
            &summary,
        )
        .await;
        kev_calls = outcome.kev_calls;
        sentences_pruned = outcome.sentences_pruned;
        title = outcome.title;
        summary = outcome.summary;
        faithfulness_p = outcome.faithfulness_p;
        decision_id = outcome.decision_id;
    }

    SynthesizedSummary {
        title,
        summary,
        used_llm,
        faithfulness_p,
        decision_id,
        sentences_pruned,
        kev_calls,
    }
}

async fn synth_and_verify_l1(
    c: &Epistia,
    llm: Option<&dyn Llm>,
    mc: &MacroCommunity,
    children: &[CommunitySummaryEntry],
    use_kev: bool,
) -> SynthesizedSummary {
    let child_refs: Vec<&CommunitySummaryEntry> = children.iter().collect();
    let (mut title, mut summary, used_llm) = summarize_macro_community(llm, mc, &child_refs).await;
    let mut faithfulness_p: Option<f32> = None;
    let mut decision_id: Option<String> = None;
    let mut sentences_pruned = 0usize;
    let mut kev_calls = 0usize;

    if use_kev {
        let state = build_macro_kev_state(mc, &child_refs);
        let outcome = verify_summary_faithfulness(
            c,
            llm,
            &state,
            MACRO_SUMMARY_SYSTEM_PROMPT,
            &build_macro_prompt(mc, &child_refs),
            &title,
            &summary,
        )
        .await;
        kev_calls = outcome.kev_calls;
        sentences_pruned = outcome.sentences_pruned;
        title = outcome.title;
        summary = outcome.summary;
        faithfulness_p = outcome.faithfulness_p;
        decision_id = outcome.decision_id;
    }

    SynthesizedSummary {
        title,
        summary,
        used_llm,
        faithfulness_p,
        decision_id,
        sentences_pruned,
        kev_calls,
    }
}

struct FaithfulnessOutcome {
    title: String,
    summary: String,
    faithfulness_p: Option<f32>,
    decision_id: Option<String>,
    sentences_pruned: usize,
    kev_calls: usize,
}

fn noul_p_true(ans: &Answer) -> f32 {
    match ans.value {
        AnswerValue::Bool(true) => ans.probability.clamp(0.0, 1.0),
        AnswerValue::Bool(false) => (1.0 - ans.probability).clamp(0.0, 1.0),
        _ => 0.5,
    }
}

/// C1-batched Kev P1 Faithfulness Gate over a newly generated summary.
/// Evaluates each sentence against the community's verified facts in a single Kev call.
/// Unsupported sentences (`p < 0.5 - margin`) are pruned; if every sentence fails and an
/// LLM is available, performs 1 grounded rewrite pass + 1 Kev re-check.
async fn verify_summary_faithfulness(
    c: &Epistia,
    llm: Option<&dyn Llm>,
    state: &Value,
    system_prompt: &str,
    base_user_prompt: &str,
    title: &str,
    summary: &str,
) -> FaithfulnessOutcome {
    let margin = c.default_margin().clamp(0.05, 0.45);
    // Strict build-time faithfulness gate: any sentence Kev rates < 0.50 (more likely
    // unsupported than supported) is pruned or triggers a grounded rewrite.
    let reject_floor: f32 = 0.50;
    let mut kev_calls = 0usize;

    let sentences = split_summary_sentences(summary);
    if sentences.is_empty() {
        return FaithfulnessOutcome {
            title: title.to_string(),
            summary: summary.to_string(),
            faithfulness_p: None,
            decision_id: None,
            sentences_pruned: 0,
            kev_calls: 0,
        };
    }

    let first = eval_sentences_with_kev(c, state, &sentences, margin).await;
    kev_calls += 1;
    let Some((scores, dec_id)) = first else {
        return FaithfulnessOutcome {
            title: title.to_string(),
            summary: summary.to_string(),
            faithfulness_p: None,
            decision_id: None,
            sentences_pruned: 0,
            kev_calls,
        };
    };

    let mut kept: Vec<(String, f32)> = Vec::new();
    let mut dropped: Vec<String> = Vec::new();
    for (sent, p) in sentences.iter().zip(scores.iter().copied()) {
        if p >= reject_floor {
            kept.push((sent.clone(), p));
        } else {
            dropped.push(sent.clone());
        }
    }

    // All sentences supported -> done in 1 Kev call!
    if dropped.is_empty() {
        let min_p = kept.iter().map(|(_, p)| *p).fold(1.0f32, f32::min);
        return FaithfulnessOutcome {
            title: title.to_string(),
            summary: summary.to_string(),
            faithfulness_p: Some(min_p),
            decision_id: dec_id,
            sentences_pruned: 0,
            kev_calls,
        };
    }

    // Some sentences supported, some unsupported -> prune unsupported directly!
    if !kept.is_empty() {
        let cleaned = kept
            .iter()
            .map(|(s, _)| s.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let min_p = kept.iter().map(|(_, p)| *p).fold(1.0f32, f32::min);
        return FaithfulnessOutcome {
            title: title.to_string(),
            summary: cleaned,
            faithfulness_p: Some(min_p),
            decision_id: dec_id,
            sentences_pruned: dropped.len(),
            kev_calls,
        };
    }

    // Every sentence was rejected -> try 1 grounded rewrite if LLM available, then re-verify.
    if let Some(llm) = llm {
        let retry_prompt = format!(
            "{base_user_prompt}\n\nIMPORTANT CORRECTION: Your previous draft contained claims NOT strictly supported by the facts above:\n- {}\nRewrite a tighter 2-3 sentence summary stating ONLY facts directly present in the entities and verified relations above. Return ONLY JSON: {{\"title\":\"...\",\"summary\":\"...\"}}",
            dropped.join("\n- ")
        );
        if let Ok(raw) = llm.complete(system_prompt, &retry_prompt).await {
            if let Some((new_title, new_summary)) = parse_summary_json(&raw) {
                let s2 = split_summary_sentences(&new_summary);
                if !s2.is_empty() {
                    if let Some((sc2, dec2)) = eval_sentences_with_kev(c, state, &s2, margin).await {
                        kev_calls += 1;
                        let kept2: Vec<(String, f32)> = s2
                            .iter()
                            .zip(sc2.iter().copied())
                            .filter(|(_, p)| *p >= reject_floor)
                            .map(|(s, p)| (s.clone(), p))
                            .collect();
                        if !kept2.is_empty() {
                            let cleaned = kept2
                                .iter()
                                .map(|(s, _)| s.as_str())
                                .collect::<Vec<_>>()
                                .join(" ");
                            let min_p = kept2.iter().map(|(_, p)| *p).fold(1.0f32, f32::min);
                            return FaithfulnessOutcome {
                                title: new_title,
                                summary: cleaned,
                                faithfulness_p: Some(min_p),
                                decision_id: dec2,
                                sentences_pruned: dropped.len() + (s2.len() - kept2.len()),
                                kev_calls,
                            };
                        }
                    }
                }
            }
        }
    }

    // Still ungrounded: keep original text but honestly stamp low calibrated faithfulness_p.
    let min_p = scores.iter().copied().fold(1.0f32, f32::min);
    FaithfulnessOutcome {
        title: title.to_string(),
        summary: summary.to_string(),
        faithfulness_p: Some(min_p),
        decision_id: dec_id,
        sentences_pruned: 0,
        kev_calls,
    }
}

async fn eval_sentences_with_kev(
    c: &Epistia,
    state: &Value,
    sentences: &[String],
    margin: f32,
) -> Option<(Vec<f32>, Option<String>)> {
    let mut qs = Questions::new();
    for (idx, sent) in sentences.iter().take(8).enumerate() {
        qs = qs.noul_with(
            format!("s{idx}"),
            format!(
                "Strictly based on the facts in state, is this summary statement supported without unsupported extrapolation: \"{sent}\"?"
            ),
            "Every factual claim in this statement is supported by the state.",
            "This statement invents, exaggerates, or contradicts facts not supported by the state.",
        );
    }
    let opts = ReasonOpts {
        margin,
        ..ReasonOpts::default()
    };
    let j = c.judge_with(state.clone(), qs, opts).await.ok()?;
    let mut out = Vec::with_capacity(sentences.len());
    for idx in 0..sentences.len() {
        let p = j
            .answers
            .get(&format!("s{idx}"))
            .map(noul_p_true)
            .unwrap_or(0.5);
        out.push(p);
    }
    Some((out, j.decision_id))
}

fn split_summary_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.trim().chars().collect();
    for i in 0..chars.len() {
        let ch = chars[i];
        cur.push(ch);
        let is_end = matches!(ch, '.' | '!' | '?');
        let next_is_boundary = i + 1 == chars.len() || chars[i + 1].is_whitespace();
        if is_end && next_is_boundary {
            // Avoid splitting abbreviations or decimal numbers like `0.8` or `e.g.`
            let prev_digit = i > 0 && chars[i - 1].is_ascii_digit();
            let next_digit = i + 1 < chars.len() && chars[i + 1].is_ascii_digit();
            if !(ch == '.' && (prev_digit && next_digit)) && cur.trim().len() >= 12 {
                out.push(cur.trim().to_string());
                cur.clear();
            }
        }
    }
    if cur.trim().len() >= 8 {
        out.push(cur.trim().to_string());
    }
    if out.len() > 8 {
        out.truncate(8);
    }
    out
}

fn build_community_kev_state(comm: &DetectedCommunity) -> Value {
    let entities: Vec<Value> = comm
        .member_snippets
        .iter()
        .take(20)
        .map(|(label, snippet)| json!({ "label": label, "description": snippet }))
        .collect();
    let facts: Vec<String> = comm
        .sample_facts
        .iter()
        .take(30)
        .map(|f| {
            let mut tags = Vec::new();
            if f.status != "confirmed" {
                tags.push(format!("tentative p={:.2}", f.judge_p.unwrap_or(0.5)));
            }
            if f.source_count >= 2 {
                tags.push(format!("{} sources", f.source_count));
            }
            if tags.is_empty() {
                format!("{} --[{}]--> {}", f.src, f.rel, f.dst)
            } else {
                format!("{} --[{}]--> {} [{}]", f.src, f.rel, f.dst, tags.join(", "))
            }
        })
        .collect();
    json!({
        "community_id": comm.id,
        "member_count": comm.member_ids.len(),
        "top_hubs": comm.top_hubs,
        "entities": entities,
        "verified_facts": facts,
    })
}

fn build_macro_kev_state(mc: &MacroCommunity, children: &[&CommunitySummaryEntry]) -> Value {
    let child_items: Vec<Value> = children
        .iter()
        .map(|ch| {
            json!({
                "community_id": ch.community_id,
                "title": ch.title,
                "members": ch.member_count,
                "faithfulness_p": ch.faithfulness_p,
                "summary": ch.summary,
            })
        })
        .collect();
    json!({
        "macro_theme_id": mc.id,
        "total_members": mc.total_members,
        "top_hubs": mc.top_hubs,
        "child_community_summaries": child_items,
    })
}

async fn summarize_one_community(
    llm: Option<&dyn Llm>,
    comm: &DetectedCommunity,
) -> (String, String, bool) {
    if let Some(llm) = llm {
        let user_prompt = build_community_prompt(comm);
        if let Ok(raw) = llm.complete(SUMMARY_SYSTEM_PROMPT, &user_prompt).await {
            if let Some((title, summary)) = parse_summary_json(&raw) {
                return (title, summary, true);
            }
        }
    }
    let (title, summary) = extractive_fallback_summary(comm);
    (title, summary, false)
}

async fn summarize_macro_community(
    llm: Option<&dyn Llm>,
    mc: &MacroCommunity,
    children: &[&CommunitySummaryEntry],
) -> (String, String, bool) {
    if let Some(llm) = llm {
        let user_prompt = build_macro_prompt(mc, children);
        if let Ok(raw) = llm.complete(MACRO_SUMMARY_SYSTEM_PROMPT, &user_prompt).await {
            if let Some((title, summary)) = parse_summary_json(&raw) {
                return (title, summary, true);
            }
        }
    }
    let title = format!(
        "Macro Theme: {}",
        mc.top_hubs
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join(" / ")
    );
    let child_titles: Vec<&str> = children.iter().map(|c| c.title.as_str()).collect();
    let summary = format!(
        "Overarching theme spanning {} sub-communities ({} entities total) covering: {}.",
        children.len(),
        mc.total_members,
        child_titles.join("; ")
    );
    (title, summary, false)
}

fn build_community_prompt(comm: &DetectedCommunity) -> String {
    let mut out = format!(
        "Community #{} ({} entities, {} internal relations, density {:.2}, {} multi-source corroborated)\nTop hubs: {}\n\nEntities:\n",
        comm.id,
        comm.member_ids.len(),
        comm.internal_edges,
        comm.density,
        comm.corroborated_edges,
        comm.top_hubs.join(", ")
    );
    for (label, snippet) in &comm.member_snippets {
        if snippet.is_empty() {
            out.push_str(&format!("- {label}\n"));
        } else {
            out.push_str(&format!("- {label}: {snippet}\n"));
        }
    }
    if !comm.sample_facts.is_empty() {
        out.push_str("\nKey relations:\n");
        for f in &comm.sample_facts {
            let mut tags = Vec::new();
            if f.status != "confirmed" {
                tags.push(format!("tentative p={:.2}", f.judge_p.unwrap_or(0.5)));
            }
            if f.source_count >= 2 {
                tags.push(format!("{}x corroborated", f.source_count));
            }
            if tags.is_empty() {
                out.push_str(&format!("- {} --[{}]--> {}\n", f.src, f.rel, f.dst));
            } else {
                out.push_str(&format!(
                    "- {} --[{}]--> {} [{}]\n",
                    f.src,
                    f.rel,
                    f.dst,
                    tags.join(", ")
                ));
            }
        }
    }
    out.push_str("\nReturn ONLY JSON: {\"title\": \"...\", \"summary\": \"...\"}");
    out
}

fn build_macro_prompt(mc: &MacroCommunity, children: &[&CommunitySummaryEntry]) -> String {
    let mut out = format!(
        "Macro Theme #{} uniting {} sub-communities ({} total entities, {} internal edges)\nTop hubs: {}\n\nChild Community Summaries:\n",
        mc.id,
        children.len(),
        mc.total_members,
        mc.total_internal_edges,
        mc.top_hubs.join(", ")
    );
    for ch in children {
        out.push_str(&format!(
            "- [Community #{} · {} entities] {}: {}\n",
            ch.community_id, ch.member_count, ch.title, ch.summary
        ));
    }
    out.push_str("\nReturn ONLY JSON: {\"title\": \"...\", \"summary\": \"...\"}");
    out
}

fn parse_summary_json(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .map(str::trim)
        .unwrap_or(trimmed)
        .strip_suffix("```")
        .map(str::trim)
        .unwrap_or(trimmed);

    let start = stripped.find('{')?;
    let end = stripped.rfind('}')?;
    if end <= start {
        return None;
    }
    let v: Value = serde_json::from_str(&stripped[start..=end]).ok()?;
    let title = v.get("title")?.as_str()?.trim().to_string();
    let summary = v.get("summary")?.as_str()?.trim().to_string();
    if title.is_empty() || summary.is_empty() {
        return None;
    }
    Some((title, summary))
}

fn extractive_fallback_summary(comm: &DetectedCommunity) -> (String, String) {
    let hubs = if comm.top_hubs.is_empty() {
        format!("Community #{}", comm.id)
    } else {
        comm.top_hubs
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join(" / ")
    };
    let title = format!("Theme: {hubs}");
    let triples_preview: Vec<String> = comm
        .sample_triples
        .iter()
        .take(5)
        .map(|(s, r, d)| format!("{s} {r} {d}"))
        .collect();
    let summary = if triples_preview.is_empty() {
        format!(
            "Cluster of {} interconnected entities centered around {}.",
            comm.member_ids.len(),
            comm.top_hubs.join(", ")
        )
    } else {
        format!(
            "Cluster of {} entities centered on {}. Representative verified relations include: {}.",
            comm.member_ids.len(),
            comm.top_hubs.join(", "),
            triples_preview.join("; ")
        )
    };
    (title, summary)
}
