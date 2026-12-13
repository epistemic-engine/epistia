//! Read-only service layer over the core (V1). Every function takes an
//! explicit namespace — one db serves many projects (D13), and the UI
//! switches between them. All writes stay out of V1 (VD3: debug actions
//! arrive in V3, through the core API only).

use epistia::app::AuditFilter;
use epistia::{Epistia, Decay, EdgeStatus, Error, ExpandOpts, Hit, NodeFilter, NodeOrder, RecallOpts};
use serde_json::{json, Value};

pub async fn namespaces(c: &Epistia) -> Vec<String> {
    c.store().namespaces().await.unwrap_or_default()
}

/// Resolve the requested namespace, falling back to "default" or the first.
pub async fn resolve_ns(c: &Epistia, requested: Option<&str>) -> String {
    if let Some(ns) = requested {
        return ns.to_string();
    }
    let all = namespaces(c).await;
    if all.iter().any(|n| n == "default") {
        "default".to_string()
    } else {
        all.first().cloned().unwrap_or_else(|| "default".to_string())
    }
}

fn hit_json(h: &Hit) -> Value {
    json!({
        "id": h.id, "label": h.label, "kind": h.kind, "rank": h.rank,
        "rrf": h.rrf,
        "via": match h.via {
            epistia::HitSource::Text => "text",
            epistia::HitSource::Semantic => "semantic",
            epistia::HitSource::Both => "both",
        },
        "p_relevant": h.p_relevant,
    })
}

/// Round `f32` config/threshold values to 4 decimal places as `f64` so JSON
/// emits `0.2` / `0.7` instead of `0.20000000298023224`.
fn round_f32(v: f32) -> f64 {
    ((v as f64) * 10_000.0).round() / 10_000.0
}

/// Fetch `node.props.materialization_state` for a slice of node IDs so Studio
/// can show subtle visual cues for `deferred` (lazy) and `out_of_scope` nodes
/// while leaving standard eager nodes completely unchanged.
async fn materialization_states_by_id(
    c: &Epistia,
    ns: &str,
    ids: &[String],
) -> std::collections::HashMap<String, String> {
    let mut out = std::collections::HashMap::new();
    if ids.is_empty() {
        return out;
    }
    if let Ok(loaded) = c.store().nodes_by_ids(ns, ids).await {
        for n in loaded {
            if let Some(id) = n.id {
                if let Some(st) = n
                    .props
                    .as_ref()
                    .and_then(|p| p.get("materialization_state"))
                    .and_then(Value::as_str)
                {
                    out.insert(id, st.to_string());
                }
            }
        }
    }
    out
}

pub async fn store_info(c: &Epistia) -> Value {
    let mut meta = serde_json::Map::new();
    for (k, v) in c.store().meta_all().await.unwrap_or_default() {
        meta.insert(k, json!(v));
    }
    let embedder = c.embedder().map(|e| json!({"model": e.model(), "dim": e.dim()}));
    let judge = c.judge_provider().map(|j| json!({"model": j.model()}));
    // D17 compatibility: sidecar/config vs the db's identity (VD9)
    let compatible = match (&embedder, meta.get("embedding_model"), meta.get("embedding_dim")) {
        (Some(e), Some(m), Some(d)) => {
            e["model"] == json!(m.as_str().unwrap_or("")) && e["dim"] == json!(d.as_str().unwrap_or("").parse::<usize>().unwrap_or(0))
        }
        _ => true, // nothing configured or nothing recorded yet
    };
    json!({
        "meta": Value::Object(meta),
        "namespaces": namespaces(c).await,
        "embedder": embedder,
        "judge": judge,
        "active_profile": c.active_profile(),
        "fallback_profile": c.fallback_profile(),
        "available_profiles": c.available_profiles(),
        "default_margin": round_f32(c.default_margin()),
        "include_tentative": c.include_tentative(),
        "min_tentative_p": round_f32(c.min_tentative_p()),
        "corroboration_alpha": round_f32(c.corroboration_alpha()),
        "embedder_compatible": compatible,
        "read_only": true,
    })
}

pub async fn search(
    c: &Epistia,
    ns: &str,
    q: &str,
    mode: &str,
    kind: Option<&str>,
    limit: usize,
) -> Result<Value, Error> {
    search_filtered(c, ns, q, mode, kind, limit, None).await
}

pub async fn search_filtered(
    c: &Epistia,
    ns: &str,
    q: &str,
    mode: &str,
    kind: Option<&str>,
    limit: usize,
    layers: Option<Vec<String>>,
) -> Result<Value, Error> {
    let mut opts = match mode {
        "hybrid" => RecallOpts::hybrid(limit),
        "semantic" => RecallOpts::semantic_only(limit),
        _ => RecallOpts::text_only(limit),
    }
    .layers_opt(layers);
    if let Some(k) = kind {
        opts = opts.kind(k);
    }
    let hits = match mode {
        "hybrid" | "semantic" => {
            let e = c.embedder().ok_or(Error::NoEmbedder)?;
            let v = e.embed(&[q.to_string()]).await?;
            c.store().recall_vectorized(ns, q, &v[0], &opts).await?
        }
        _ => c.store().recall_text(ns, q, &opts).await?,
    };
    Ok(json!({
        "mode": mode,
        "namespace": ns,
        "hits": hits.iter().map(hit_json).collect::<Vec<_>>(),
    }))
}

pub async fn node_detail(c: &Epistia, ns: &str, id: &str) -> Result<Value, Error> {
    let node = c
        .store()
        .get_node(ns, id)
        .await?
        .filter(|n| n.deleted_at.is_none())
        .ok_or_else(|| Error::Other(format!("node {id} not found in namespace {ns}")))?;
    let raw_edges = c.store().resolved_edges_for_node(ns, id).await?;
    let mentions: Vec<Value> = c
        .store()
        .mentions_for_nodes(&[id.to_string()])
        .await?
        .remove(id)
        .unwrap_or_default()
        .into_iter()
        .map(|m| {
            json!({
                "char_start": m.char_start,
                "char_end": m.char_end,
                "uri": m.uri,
                "source_id": m.source_id,
            })
        })
        .collect();
    let decisions: Vec<Value> = c
        .store()
        .decisions_for_node(ns, id, 50)
        .await?
        .into_iter()
        .map(|d| {
            json!({
                "id": d.id,
                "qtype": d.qtype,
                "model": d.model,
                "created_at": d.created_at,
            })
        })
        .collect();
    let edge_ids: Vec<String> = raw_edges.iter().map(|e| e.id.clone()).collect();
    let edge_usage = c.store().edge_usage_stats(ns, &edge_ids).await;
    let edge_corroborations = c
        .store()
        .edge_evidence_for_edges(ns, &edge_ids)
        .await
        .unwrap_or_default();
    let min_tp = c.min_tentative_p();
    let edges: Vec<Value> = raw_edges
        .into_iter()
        .map(|e| {
            let eu = edge_usage.get(&e.id);
            let corr = edge_corroborations.get(&e.id).cloned().unwrap_or_default();
            let source_count = corr.len();
            let certainty = epistia::edge_certainty_band(&e.status, e.judge_p, min_tp);
            let ev_val: Value = e
                .evidence
                .as_deref()
                .and_then(|s| serde_json::from_str(s).ok())
                .unwrap_or(Value::Null);
            json!({
                "id": e.id,
                "src": e.src,
                "dst": e.dst,
                "weight": e.weight,
                "judge_p": e.judge_p,
                "status": e.status,
                "certainty": certainty,
                "source_count": source_count,
                "corroborations": corr,
                "relation": e.rel_label,
                "rel_body": e.rel_body,
                "src_label": e.src_label,
                "src_kind": e.src_kind,
                "dst_label": e.dst_label,
                "dst_kind": e.dst_kind,
                "layer": e.layer,
                "created_at": e.created_at,
                "valid_from": e.valid_from,
                "valid_until": e.valid_until,
                "age_days": eu.map(|u| u.age_days),
                "use_count": eu.map(|u| u.use_count).unwrap_or(0),
                "traversal_visits": eu.map(|u| u.traversal_visits).unwrap_or(0),
                "judge_inclusions": eu.map(|u| u.judge_inclusions).unwrap_or(0),
                "last_used_at": eu.and_then(|u| u.last_used_at.clone()),
                "evidence": ev_val,
            })
        })
        .collect();
    let node_usage = c.store().node_usage_stats(ns, &[id.to_string()]).await;
    Ok(json!({
        "node": {
            "id": node.id, "kind": node.kind, "label": node.label, "slug": node.slug,
            "body": node.body, "confidence": node.confidence, "source_id": node.source_id,
            "layer": node.layer, "props": node.props,
        },
        "usage": node_usage.get(id),
        "edges": edges,
        "mentions": mentions,
        "decisions": decisions,
    }))
}

fn edge_statuses(proposed: bool, superseded: bool) -> Vec<EdgeStatus> {
    let mut s = vec![EdgeStatus::Confirmed];
    if proposed {
        s.push(EdgeStatus::Tentative);
        s.push(EdgeStatus::Proposed);
    }
    if superseded {
        s.push(EdgeStatus::Superseded);
    }
    s
}

/// Whole-graph overview for the namespace (backwards-compatible wrapper at `now`).
pub async fn graph_overview(
    c: &Epistia,
    ns: &str,
    limit: usize,
    proposed: bool,
    superseded: bool,
) -> Result<Value, Error> {
    graph_overview_as_of(c, ns, limit, proposed, superseded, None).await
}

/// Bi-temporal connected-first overview for the namespace at optional `as_of` ISO-8601 date.
pub async fn graph_overview_as_of(
    c: &Epistia,
    ns: &str,
    limit: usize,
    proposed: bool,
    superseded: bool,
    as_of: Option<&str>,
) -> Result<Value, Error> {
    graph_overview_filtered(c, ns, limit, proposed, None, superseded, as_of, None).await
}

#[allow(clippy::too_many_arguments)]
pub async fn graph_overview_filtered(
    c: &Epistia,
    ns: &str,
    limit: usize,
    proposed: bool,
    tentative: Option<bool>,
    superseded: bool,
    as_of: Option<&str>,
    layers: Option<&[String]>,
) -> Result<Value, Error> {
    use std::cmp::Reverse;
    use std::collections::{BinaryHeap, HashMap, HashSet};

    let cutoff_opt: Option<String> = match as_of.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => Some(epistia::normalize_timestamp(raw)?),
        None => if superseded { None } else { Some(epistia::now_utc_iso()) },
    };
    let effective_superseded = superseded || as_of.map(str::trim).is_some_and(|s| !s.is_empty());
    let include_tent = tentative.unwrap_or_else(|| c.include_tentative());
    let min_tp = c.min_tentative_p();
    let layer_filter: Option<Vec<String>> = layers
        .map(|ls| {
            ls.iter()
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty());

    let statuses = edge_statuses(proposed || include_tent, effective_superseded);

    // 1) Load all content nodes in `ns` (filtered by optional `layers`).
    let content_nodes = c.store().content_nodes_summary(ns).await?;
    let mut all_nodes: Vec<(String, String, String, String)> =
        Vec::with_capacity(content_nodes.len());
    let mut id_to_idx: HashMap<String, usize> = HashMap::with_capacity(content_nodes.len());
    for n in content_nodes {
        if let Some(lf) = &layer_filter {
            if !lf.iter().any(|l| l.eq_ignore_ascii_case(&n.layer)) {
                continue;
            }
        }
        let idx = all_nodes.len();
        id_to_idx.insert(n.id.clone(), idx);
        all_nodes.push((n.id, n.label, n.kind, n.layer));
    }
    let total_content_nodes = all_nodes.len() as i64;

    // 2) Load all status- and validity-matching edges between content nodes and build degree + adjacency.
    let mut all_edges: Vec<epistia::ResolvedEdgeRow> = Vec::new();
    let mut deg: Vec<i64> = vec![0; all_nodes.len()];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); all_nodes.len()];
    for e in c.store().resolved_edges(ns, &statuses, cutoff_opt.as_deref()).await? {
        if let Some(lf) = &layer_filter {
            if !lf.iter().any(|l| l.eq_ignore_ascii_case(&e.layer)) {
                continue;
            }
        }
        if !proposed {
            if e.status == "proposed" {
                continue;
            }
            if e.status == "tentative"
                && (!include_tent || !e.judge_p.is_some_and(|p| p + 1e-6 >= min_tp as f64))
            {
                continue;
            }
        }
        if let (Some(&si), Some(&di)) = (id_to_idx.get(&e.src), id_to_idx.get(&e.dst)) {
            deg[si] += 1;
            if si != di {
                deg[di] += 1;
                adj[si].push(di);
                adj[di].push(si);
            }
            all_edges.push(e);
        }
    }

    // 3) Rank all content nodes globally by (deg DESC, created ASC) for hubs + component seeding.
    let mut ranked: Vec<usize> = (0..all_nodes.len()).collect();
    ranked.sort_by(|&a, &b| deg[b].cmp(&deg[a]).then_with(|| a.cmp(&b)));

    let hubs: Vec<Value> = ranked
        .iter()
        .take(15)
        .map(|&idx| {
            let (id, label, kind, layer) = &all_nodes[idx];
            json!({"id": id, "label": label, "kind": kind, "layer": layer, "degree": deg[idx]})
        })
        .collect();

    // 4) Connected-first selection up to `limit`:
    //    Expand from highest-degree unvisited connected hubs using a degree-ordered frontier.
    //    Only start a new connected component if >= 2 slots remain (when limit >= 2) so no
    //    connected node is ever added as an isolated fake island.
    let mut selected: Vec<usize> = Vec::with_capacity(limit.min(all_nodes.len()));
    let mut in_selected: Vec<bool> = vec![false; all_nodes.len()];
    let mut in_frontier: Vec<bool> = vec![false; all_nodes.len()];

    if limit > 0 {
        for &seed in &ranked {
            if selected.len() >= limit {
                break;
            }
            if deg[seed] == 0 {
                break; // Remaining ranked nodes are truly isolated; handle in pass 2.
            }
            if in_selected[seed] {
                continue;
            }
            // Avoid adding a solitary seed of a new component with 0 visible neighbors.
            let has_unselected_neighbor = adj[seed].iter().any(|&nb| !in_selected[nb]);
            if limit >= 2 && selected.len() + 2 > limit && has_unselected_neighbor {
                break;
            }

            let mut heap: BinaryHeap<(i64, Reverse<usize>)> = BinaryHeap::new();
            heap.push((deg[seed], Reverse(seed)));
            in_frontier[seed] = true;

            while let Some((_, Reverse(u))) = heap.pop() {
                if selected.len() >= limit {
                    break;
                }
                if in_selected[u] {
                    continue;
                }
                in_selected[u] = true;
                selected.push(u);
                for &v in &adj[u] {
                    if !in_selected[v] && !in_frontier[v] {
                        in_frontier[v] = true;
                        heap.push((deg[v], Reverse(v)));
                    }
                }
            }
        }

        // Pass 2: if all connected nodes fit and slots remain, include truly isolated (deg=0) nodes.
        if selected.len() < limit {
            for &idx in &ranked {
                if selected.len() >= limit {
                    break;
                }
                if !in_selected[idx] && deg[idx] == 0 {
                    in_selected[idx] = true;
                    selected.push(idx);
                }
            }
        }
    }

    let included: HashSet<&str> = selected.iter().map(|&idx| all_nodes[idx].0.as_str()).collect();
    let kept_edges: Vec<_> = all_edges
        .into_iter()
        .filter(|e| included.contains(e.src.as_str()) && included.contains(e.dst.as_str()))
        .collect();
    let kept_ids: Vec<String> = kept_edges.iter().map(|e| e.id.clone()).collect();
    let src_counts = c
        .store()
        .edge_source_counts(ns, &kept_ids)
        .await
        .unwrap_or_default();
    let mut edges = Vec::with_capacity(kept_edges.len());
    for e in kept_edges {
        let certainty = epistia::edge_certainty_band(&e.status, e.judge_p, min_tp);
        let source_count = src_counts.get(&e.id).copied().unwrap_or(0);
        edges.push(json!({"data": {
            "id": e.id, "source": e.src, "target": e.dst,
            "relation": e.rel_label, "rel_body": e.rel_body, "rel_id": e.rel_id,
            "layer": e.layer,
            "status": e.status, "certainty": certainty,
            "weight": e.weight, "judge_p": e.judge_p, "source_count": source_count,
            "valid_from": e.valid_from, "valid_until": e.valid_until,
        }}));
    }

    let selected_ids: Vec<String> = selected.iter().map(|&idx| all_nodes[idx].0.clone()).collect();
    let mat_states = materialization_states_by_id(c, ns, &selected_ids).await;

    let nodes: Vec<Value> = selected
        .iter()
        .map(|&idx| {
            let (id, label, kind, layer) = &all_nodes[idx];
            let mut data = json!({
                "id": id, "label": label, "kind": kind, "layer": layer,
                "depth": 0, "degree": deg[idx], "root": false,
            });
            if let Some(ms) = mat_states.get(id) {
                data["materialization_state"] = json!(ms);
            }
            json!({"data": data})
        })
        .collect();

    Ok(json!({
        "namespace": ns,
        "as_of": as_of,
        "elements": {"nodes": nodes, "edges": edges},
        "node_count": nodes.len(),
        "edge_count": edges.len(),
        "total_nodes": total_content_nodes,
        "truncated": (nodes.len() as i64) < total_content_nodes,
        "hubs": hubs,
    }))
}

#[allow(clippy::too_many_arguments)]
pub async fn neighborhood(
    c: &Epistia,
    ns: &str,
    id: &str,
    hops: u8,
    via: Option<Vec<String>>,
    inverses: bool,
    proposed: bool,
    superseded: bool,
    direction: &str,
) -> Result<Value, Error> {
    neighborhood_as_of(c, ns, id, hops, via, inverses, proposed, superseded, direction, None).await
}

#[allow(clippy::too_many_arguments)]
pub async fn neighborhood_as_of(
    c: &Epistia,
    ns: &str,
    id: &str,
    hops: u8,
    via: Option<Vec<String>>,
    inverses: bool,
    proposed: bool,
    superseded: bool,
    direction: &str,
    as_of: Option<&str>,
) -> Result<Value, Error> {
    neighborhood_filtered(
        c, ns, id, hops, via, inverses, proposed, None, superseded, direction, as_of, None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn neighborhood_filtered(
    c: &Epistia,
    ns: &str,
    id: &str,
    hops: u8,
    via: Option<Vec<String>>,
    inverses: bool,
    proposed: bool,
    tentative: Option<bool>,
    superseded: bool,
    direction: &str,
    as_of: Option<&str>,
    layers: Option<&[String]>,
) -> Result<Value, Error> {
    let include_tent = tentative.unwrap_or_else(|| c.include_tentative());
    let min_tp = c.min_tentative_p();
    let clean_as_of = as_of.map(str::trim).filter(|s| !s.is_empty());
    let layer_filter: Option<Vec<String>> = layers
        .map(|ls| {
            ls.iter()
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty());
    if direction == "out" && !superseded && clean_as_of.is_none() {
        let mut opts = ExpandOpts::from(&[id])
            .hops(hops)
            .follow_inverses(inverses)
            .include_proposed(proposed)
            .layers_opt(layer_filter.clone());
        if !proposed {
            if include_tent {
                opts = opts.min_tentative_p(Some(min_tp));
            } else {
                opts = opts.strict_confirmed(true);
            }
        }
        if let Some(v) = via {
            opts = opts.via(&v);
        }
        let sub = c.store().expand(ns, &opts, &Decay::default()).await?;
        let rel_ids: Vec<String> = sub.edges.iter().map(|e| e.rel_id.clone()).collect();
        let rels = c.store().nodes_by_ids(ns, &rel_ids).await?;
        let rel_info = |rid: &str| -> (String, String) {
            rels.iter()
                .find(|n| n.id.as_deref() == Some(rid))
                .map(|n| (n.label.clone(), n.body.clone()))
                .unwrap_or_default()
        };
        let mut deg_map: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for e in &sub.edges {
            *deg_map.entry(e.src.clone()).or_default() += 1;
            *deg_map.entry(e.dst.clone()).or_default() += 1;
        }
        let sub_ids: Vec<String> = sub.nodes.iter().map(|n| n.id.clone()).collect();
        let mat_states = materialization_states_by_id(c, ns, &sub_ids).await;
        let nodes: Vec<Value> = sub
            .nodes
            .iter()
            .map(|n| {
                let mut data = json!({
                    "id": n.id, "label": n.label, "kind": n.kind, "layer": n.layer,
                    "depth": n.depth, "degree": deg_map.get(&n.id).copied().unwrap_or(0),
                    "root": n.id == id,
                });
                if let Some(ms) = mat_states.get(&n.id) {
                    data["materialization_state"] = json!(ms);
                }
                json!({"data": data})
            })
            .collect();
        let edges: Vec<Value> = sub
            .edges
            .iter()
            .map(|e| {
                let (rel_label, rel_body) = rel_info(&e.rel_id);
                let certainty = e.certainty(min_tp);
                json!({"data": {
                    "id": e.id, "source": e.src, "target": e.dst,
                    "relation": rel_label, "rel_body": rel_body, "rel_id": e.rel_id,
                    "layer": e.layer,
                    "status": e.status, "certainty": certainty,
                    "weight": e.weight, "score": e.score,
                    "judge_p": e.judge_p, "source_count": e.source_count,
                    "valid_from": e.valid_from, "valid_until": e.valid_until,
                }})
            })
            .collect();
        return Ok(json!({
            "root": id, "namespace": ns, "hops": hops, "direction": direction,
            "as_of": clean_as_of,
            "elements": {"nodes": nodes, "edges": edges},
            "node_count": sub.nodes.len(), "edge_count": sub.edges.len(),
        }));
    }

    let cutoff_opt: Option<String> = match clean_as_of {
        Some(raw) => Some(epistia::normalize_timestamp(raw)?),
        None => if superseded { None } else { Some(epistia::now_utc_iso()) },
    };
    let effective_superseded = superseded || clean_as_of.is_some();

    // Bidirectional ("both") or incoming ("in") BFS over edge_resolved so
    // users can always follow one-way edges backward as well as forward.
    if !c.store().node_exists(ns, id).await? {
        return Ok(json!({
            "root": id, "namespace": ns, "hops": hops, "direction": direction,
            "as_of": clean_as_of,
            "elements": {"nodes": [], "edges": []},
            "node_count": 0, "edge_count": 0,
        }));
    }

    let statuses = edge_statuses(proposed || include_tent, effective_superseded);
    let via_set: Option<std::collections::HashSet<String>> = via.map(|v| v.into_iter().collect());
    let allowed_node_ids: Option<std::collections::HashSet<String>> =
        if let Some(lf) = &layer_filter {
            let all = c.store().content_nodes_summary(ns).await?;
            Some(
                all.into_iter()
                    .filter(|n| lf.iter().any(|l| l.eq_ignore_ascii_case(&n.layer)))
                    .map(|n| n.id)
                    .collect(),
            )
        } else {
            None
        };
    let mut all_edges = c.store().resolved_edges(ns, &statuses, cutoff_opt.as_deref()).await?;
    if let Some(lf) = &layer_filter {
        all_edges.retain(|e| {
            lf.iter().any(|l| l.eq_ignore_ascii_case(&e.layer))
                && allowed_node_ids
                    .as_ref()
                    .is_none_or(|ok| ok.contains(&e.src) && ok.contains(&e.dst))
        });
    }
    if !proposed {
        all_edges.retain(|e| {
            if e.status == "proposed" {
                return false;
            }
            if e.status == "tentative" {
                return include_tent && e.judge_p.is_some_and(|p| p + 1e-6 >= min_tp as f64);
            }
            true
        });
    }
    if let Some(vs) = &via_set {
        all_edges.retain(|e| vs.contains(&e.rel_id));
    }

    let mut depth_map: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut queue: std::collections::VecDeque<(String, u32)> = std::collections::VecDeque::new();
    depth_map.insert(id.to_string(), 0);
    queue.push_back((id.to_string(), 0));

    while let Some((cur, d)) = queue.pop_front() {
        if d >= hops as u32 {
            continue;
        }
        for e in &all_edges {
            if direction == "both" {
                if e.src == cur && !depth_map.contains_key(&e.dst) {
                    depth_map.insert(e.dst.clone(), d + 1);
                    queue.push_back((e.dst.clone(), d + 1));
                }
                if e.dst == cur && !depth_map.contains_key(&e.src) {
                    depth_map.insert(e.src.clone(), d + 1);
                    queue.push_back((e.src.clone(), d + 1));
                }
            } else if direction == "out" && e.src == cur && !depth_map.contains_key(&e.dst) {
                depth_map.insert(e.dst.clone(), d + 1);
                queue.push_back((e.dst.clone(), d + 1));
            } else if direction == "in" && e.dst == cur && !depth_map.contains_key(&e.src) {
                depth_map.insert(e.src.clone(), d + 1);
                queue.push_back((e.src.clone(), d + 1));
            }
        }
    }

    let reached_ids: Vec<String> = depth_map.keys().cloned().collect();
    let kept_edges: Vec<_> = all_edges
        .into_iter()
        .filter(|e| depth_map.contains_key(&e.src) && depth_map.contains_key(&e.dst))
        .collect();
    let kept_ids: Vec<String> = kept_edges.iter().map(|e| e.id.clone()).collect();
    let src_counts = c
        .store()
        .edge_source_counts(ns, &kept_ids)
        .await
        .unwrap_or_default();
    let mut deg_map: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut edges = Vec::with_capacity(kept_edges.len());
    for e in kept_edges {
        *deg_map.entry(e.src.clone()).or_default() += 1;
        *deg_map.entry(e.dst.clone()).or_default() += 1;
        let certainty = epistia::edge_certainty_band(&e.status, e.judge_p, min_tp);
        let source_count = src_counts.get(&e.id).copied().unwrap_or(0);
        edges.push(json!({"data": {
            "id": e.id, "source": e.src, "target": e.dst,
            "relation": e.rel_label, "rel_body": e.rel_body, "rel_id": e.rel_id,
            "layer": e.layer,
            "status": e.status, "certainty": certainty,
            "weight": e.weight, "judge_p": e.judge_p, "source_count": source_count,
            "valid_from": e.valid_from, "valid_until": e.valid_until,
        }}));
    }

    let mut reached_nodes = c.store().nodes_by_ids(ns, &reached_ids).await?;
    reached_nodes.sort_by_key(|n| {
        let nid = n.id.as_deref().unwrap_or_default();
        (depth_map.get(nid).copied().unwrap_or(99), n.label.clone())
    });
    let nodes: Vec<Value> = reached_nodes
        .iter()
        .map(|n| {
            let nid = n.id.as_deref().unwrap_or_default();
            json!({"data": {
                "id": nid, "label": n.label, "kind": n.kind, "layer": n.layer,
                "depth": depth_map.get(nid).copied().unwrap_or(0),
                "degree": deg_map.get(nid).copied().unwrap_or(0),
                "root": nid == id,
            }})
        })
        .collect();

    Ok(json!({
        "root": id, "namespace": ns, "hops": hops, "direction": direction,
        "elements": {"nodes": nodes, "edges": edges},
        "node_count": nodes.len(), "edge_count": edges.len(),
    }))
}

pub async fn relations(c: &Epistia, ns: &str) -> Result<Value, Error> {
    let rels = c.store().relation_nodes(ns).await?;
    let mut aliases = serde_json::Map::new();
    for a in c.store().relation_aliases(ns).await? {
        aliases.insert(
            a.alias_id,
            json!({"canonical": a.canonical_id, "judge_p": a.judge_p, "label": a.canonical_label}),
        );
    }
    let inverses: Vec<Value> = c
        .store()
        .relation_inverses(ns)
        .await?
        .into_iter()
        .map(|i| {
            json!({
                "rel_a": i.rel_a, "rel_b": i.rel_b,
                "judge_p": i.judge_p,
                "label_a": i.label_a, "label_b": i.label_b,
            })
        })
        .collect();
    let list: Vec<Value> = rels
        .iter()
        .map(|n| {
            let id = n.id.clone().unwrap_or_default();
            json!({
                "id": id, "label": n.label, "body": n.body,
                "alias_of": aliases.get(&id),
            })
        })
        .collect();
    Ok(json!({"relations": list, "inverses": inverses}))
}

// -- V2: decision inspector + reason inspector -------------------------------

/// Display-only re-derivation of the D40 margin/gate from a raw response.
pub fn answers_display(response: &Value, margin: f32) -> Value {
    let mut out = serde_json::Map::new();
    let gate = |m: f32| if m >= margin { "accepted" } else { "below_margin" };
    if let Some(answers) = response.get("answers").and_then(|a| a.as_object()) {
        for (id, a) in answers {
            let t = a.get("type").and_then(|t| t.as_str()).unwrap_or("");
            let probs: serde_json::Map<String, Value> = a
                .get("probabilities")
                .and_then(|p| p.as_object())
                .cloned()
                .unwrap_or_default();
            let conf = a.get("confidence").and_then(|c| c.as_f64()).unwrap_or(0.0);
            let entry = match t {
                "noul" => {
                    let p = a.get("noul").and_then(|p| p.as_f64()).unwrap_or(0.0);
                    let value = p > 0.5;
                    let m = (p - 0.5).abs();
                    json!({"type": t, "value": value, "probability": if value { p } else { 1.0 - p },
                           "margin": m, "gate": gate(m as f32), "confidence": p.max(1.0 - p),
                           "probabilities": {"true": p, "false": 1.0 - p}})
                }
                "choice" => {
                    let winner = a.get("choice").and_then(|w| w.as_str()).unwrap_or("");
                    let p1 = probs.get(winner).and_then(|p| p.as_f64()).unwrap_or(0.0);
                    let p2 = probs.iter().filter(|(k, _)| k.as_str() != winner)
                        .filter_map(|(_, v)| v.as_f64()).fold(0.0f64, f64::max);
                    let m = p1 - p2;
                    json!({"type": t, "value": winner, "probability": p1, "margin": m,
                           "gate": gate(m as f32), "confidence": conf, "probabilities": probs})
                }
                "score" => {
                    let mean = a.get("score").and_then(|s| s.as_f64()).unwrap_or(0.0);
                    let mode_p = probs.values().filter_map(|v| v.as_f64()).fold(0.0f64, f64::max);
                    json!({"type": t, "value": mean, "probability": mode_p, "margin": conf,
                           "gate": gate(conf as f32), "confidence": conf, "probabilities": probs,
                           "legend": a.get("legend").cloned().unwrap_or(Value::Null)})
                }
                _ => json!({"type": t, "raw": a}),
            };
            out.insert(id.clone(), entry);
        }
    }
    Value::Object(out)
}

/// Render the archived state the judge saw, as graph elements or text.
fn state_view(state: &Value) -> Value {
    let node_el = |n: &Value| -> Value {
        json!({"data": {
            "id": n.get("id").and_then(|i| i.as_str()).unwrap_or(""),
            "label": n.get("label").and_then(|l| l.as_str()).unwrap_or(""),
            "kind": n.get("kind").and_then(|k| k.as_str()).unwrap_or("concept"),
            "body": n.get("body").and_then(|b| b.as_str()).unwrap_or(""),
        }})
    };
    let edge_el = |e: &Value, i: usize| -> Value {
        let rel = e.get("relation").cloned().unwrap_or(Value::Null);
        json!({"data": {
            "id": e.get("id").and_then(|x| x.as_str()).map(String::from).unwrap_or_else(|| format!("se{i}")),
            "source": e.get("src").and_then(|x| x.as_str()).unwrap_or(""),
            "target": e.get("dst").and_then(|x| x.as_str()).unwrap_or(""),
            "relation": rel.get("label").and_then(|x| x.as_str()).unwrap_or(""),
            "rel_body": rel.get("body").and_then(|x| x.as_str()).unwrap_or(""),
            "status": e.get("status").and_then(|x| x.as_str()).unwrap_or("confirmed"),
        }})
    };
    if let Some(s) = state.as_str() {
        return json!({"kind": "text", "text": s});
    }
    if let Some(nodes) = state.get("nodes").and_then(|n| n.as_array()) {
        let edges = state.get("edges").and_then(|e| e.as_array()).cloned().unwrap_or_default();
        return json!({"kind": "graph",
            "elements": {
                "nodes": nodes.iter().map(node_el).collect::<Vec<_>>(),
                "edges": edges.iter().enumerate().map(|(i, e)| edge_el(e, i)).collect::<Vec<_>>(),
            },
            "query": state.get("query").cloned().unwrap_or(Value::Null)});
    }
    if let Some(rels) = state.get("existing_relations").and_then(|n| n.as_array()) {
        return json!({"kind": "graph", "elements": {
            "nodes": rels.iter().map(|r| { let mut v = node_el(r); v["data"]["kind"] = json!("relation"); v }).collect::<Vec<_>>(),
            "edges": []}});
    }
    if let Some(path) = state.get("path").and_then(|p| p.as_array()) {
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (i, step) in path.iter().enumerate() {
            for key in ["from", "to"] {
                if let Some(n) = step.get(key) {
                    let id = n.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    if seen.insert(id.clone()) {
                        nodes.push(node_el(n));
                    }
                }
            }
            if let (Some(f), Some(t)) = (step.get("from"), step.get("to")) {
                let rels = step.get("relations").and_then(|r| r.as_array()).cloned().unwrap_or_default();
                let rel = rels.first().cloned().unwrap_or(json!({"label": "step", "body": ""}));
                edges.push(json!({"data": {
                    "id": format!("pe{i}"),
                    "source": f.get("id").and_then(|x| x.as_str()).unwrap_or(""),
                    "target": t.get("id").and_then(|x| x.as_str()).unwrap_or(""),
                    "relation": rel.get("label").and_then(|x| x.as_str()).unwrap_or(""),
                    "rel_body": rel.get("body").and_then(|x| x.as_str()).unwrap_or(""),
                    "status": "confirmed"}}));
            }
        }
        return json!({"kind": "graph", "elements": {"nodes": nodes, "edges": edges}});
    }
    if state.get("edge_a").is_some() && state.get("edge_b").is_some() {
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (i, key) in ["edge_a", "edge_b"].iter().enumerate() {
            let e = &state[key];
            for part in ["src", "relation", "dst"] {
                if let Some(n) = e.get(part) {
                    let id = n.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    if !id.is_empty() && seen.insert(id.clone()) {
                        let mut v = node_el(n);
                        if part == "relation" { v["data"]["kind"] = json!("relation"); }
                        nodes.push(v);
                    }
                }
            }
            edges.push(json!({"data": {
                "id": format!("ce{i}"),
                "source": e["src"].get("id").and_then(|x| x.as_str()).unwrap_or(""),
                "target": e["dst"].get("id").and_then(|x| x.as_str()).unwrap_or(""),
                "relation": e["relation"].get("label").and_then(|x| x.as_str()).unwrap_or(""),
                "rel_body": e["relation"].get("body").and_then(|x| x.as_str()).unwrap_or(""),
                "status": e.get("status").and_then(|x| x.as_str()).unwrap_or("confirmed")}}));
        }
        return json!({"kind": "graph", "elements": {"nodes": nodes, "edges": edges}});
    }
    json!({"kind": "text", "text": serde_json::to_string_pretty(state).unwrap_or_default()})
}

pub async fn decisions_list(c: &Epistia, ns: &str, qtype: Option<&str>, limit: usize) -> Value {
    let rows: Vec<Value> = c
        .store()
        .decisions_list(ns, qtype, limit)
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|d| {
            let qids: Vec<String> = serde_json::from_str::<Value>(&d.request)
                .ok()
                .and_then(|v| v.get("questions").and_then(|q| q.as_object()).map(|m| m.keys().cloned().collect()))
                .unwrap_or_default();
            json!({
                "id": d.id,
                "qtype": d.qtype,
                "model": d.model,
                "created_at": d.created_at,
                "state_sha256": d.state_sha256,
                "questions": qids,
            })
        })
        .collect();
    json!({"decisions": rows})
}

pub async fn decision_detail(c: &Epistia, id: &str, margin: f32) -> Result<Value, Error> {
    let Some(rec) = c.store().get_decision(id).await? else {
        return Err(Error::Other(format!("decision {id} not found")));
    };
    let req: Value = serde_json::from_str(&rec.request).unwrap_or(Value::Null);
    let resp: Value = serde_json::from_str(&rec.response).unwrap_or(Value::Null);
    Ok(json!({
        "id": rec.id,
        "namespace": rec.namespace.unwrap_or_else(|| "default".into()),
        "qtype": rec.qtype,
        "model": rec.model,
        "created_at": rec.created_at,
        "state_sha256": req.get("state").map(epistia::judge::state_sha256).unwrap_or_default(),
        "request": req,
        "response": resp,
        "state_view": state_view(req.get("state").unwrap_or(&Value::Null)),
        "answers": answers_display(&resp, margin),
        "usage": resp.get("usage").cloned().unwrap_or(Value::Null),
    }))
}

/// Replay an archived decision with the currently configured judge (a live
/// judge call, logged like any other; the graph is untouched). Model swapping
/// across providers needs a provider registry — later.
pub async fn replay(c: &Epistia, id: &str, margin: f32) -> Result<Value, Error> {
    let _j = c.judge_provider().ok_or(Error::NoJudge)?;
    let Some(rec) = c.store().get_decision(id).await? else {
        return Err(Error::Other(format!("decision {id} not found")));
    };
    let req: Value = serde_json::from_str(&rec.request).map_err(|e| Error::Other(format!("archived request unparseable: {e}")))?;
    let state = req.get("state").cloned().unwrap_or(Value::Null);
    let questions = rebuild_questions(req.get("questions").unwrap_or(&Value::Null))?;
    let old = answers_display(&serde_json::from_str(&rec.response).unwrap_or(Value::Null), margin);
    // log under the ORIGINAL decision's namespace, not the facade's (D13)
    let orig_ns = rec.namespace.unwrap_or_else(|| "default".into());
    let jud = epistia::reason::ask_logged(
        c.store(), _j.as_ref(), &orig_ns, &state, &questions,
        // archived state was accepted once; provider enforces its own limit
        &epistia::ReasonOpts { margin, state_budget_override: Some(usize::MAX), ..Default::default() },
    ).await?;
    let new_resp: Value = serde_json::from_str(&jud.raw_response).unwrap_or(Value::Null);
    let new = answers_display(&new_resp, margin);
    let mut diff = Vec::new();
    let prob = |v: &Value| v.get("probability").and_then(|p| p.as_f64()).unwrap_or(0.0);
    if let (Some(o), Some(n)) = (old.as_object(), new.as_object()) {
        for (qid, na) in n {
            let oa = o.get(qid);
            // decision models are not bit-deterministic: 4th-decimal drift is
            // noise, not a changed judgement (value/gate/≥0.01 drift is)
            let (changed, delta) = match oa {
                Some(o) => (
                    o.get("value") != na.get("value")
                        || o.get("gate") != na.get("gate")
                        || (prob(o) - prob(na)).abs() >= 0.01,
                    prob(na) - prob(o),
                ),
                None => (true, 0.0),
            };
            diff.push(json!({
                "question": qid,
                "old": oa.cloned().unwrap_or(Value::Null),
                "new": na,
                "changed": changed,
                "delta_p": delta,
            }));
        }
    }
    Ok(json!({
        "original_decision": id,
        "new_decision": jud.decision_id,
        "model": jud.model,
        "usage": {"input_tokens": jud.usage.input_tokens, "output_tokens": jud.usage.output_tokens},
        "answers": new,
        "diff": diff,
    }))
}

fn rebuild_questions(qs: &Value) -> Result<epistia::Questions, Error> {
    let mut out = epistia::Questions::new();
    let Some(map) = qs.as_object() else {
        return Err(Error::Other("archived questions missing".into()));
    };
    for (id, q) in map {
        let instr = q.get("instructions").and_then(|i| i.as_str()).unwrap_or("");
        match q.get("type").and_then(|t| t.as_str()).unwrap_or("") {
            "noul" => {
                let cr = q.get("criteria").cloned().unwrap_or(Value::Null);
                out = out.noul_with(
                    id.clone(),
                    instr,
                    cr.get("true").and_then(|x| x.as_str()).unwrap_or("The state supports this statement."),
                    cr.get("false").and_then(|x| x.as_str()).unwrap_or("The state does not support it, or contradicts it."),
                );
            }
            "choice" => {
                let opts: Vec<(String, Option<String>)> = q
                    .get("criteria")
                    .and_then(|c| c.as_object())
                    .map(|m| m.iter().map(|(k, v)| (k.clone(), v.as_str().map(String::from))).collect())
                    .unwrap_or_default();
                out = out.choice_dyn(id.clone(), instr, opts);
            }
            "score" => {
                let levels: Vec<String> = q
                    .get("criteria")
                    .and_then(|c| c.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                    .unwrap_or_default();
                let refs: Vec<&str> = levels.iter().map(|s| s.as_str()).collect();
                out = out.score(id.clone(), instr, &refs);
            }
            other => return Err(Error::Other(format!("unknown archived question type {other}"))),
        }
    }
    Ok(out)
}

/// Live reason() run rendered for the inspector: funnel hits with p_relevant,
/// the pruned subgraph as elements (pruned nodes ghosted), winner marked.
pub async fn reason_inspect(
    c: &Epistia,
    ns: &str,
    query: &str,
    funnel: usize,
    hops: u8,
    margin: f32,
) -> Result<Value, Error> {
    let ra = epistia::reason::reason_query(
        c.store(),
        c.judge_provider().ok_or(Error::NoJudge)?.as_ref(),
        c.embedder().map(|e| e.as_ref()),
        ns,
        query,
        &epistia::ReasonOpts { margin, ..Default::default() },
        funnel,
        hops,
    )
    .await?;
    let mut ids = ra.provenance.node_ids.clone();
    ids.extend(ra.pruned.iter().cloned());
    let nodes = c.store().nodes_by_ids(ns, &ids).await?;
    let node_els: Vec<Value> = nodes
        .iter()
        .map(|n| {
            let id = n.id.clone().unwrap_or_default();
            json!({"data": {
                "id": id, "label": n.label, "kind": n.kind, "body": n.body,
                "pruned": ra.pruned.contains(&id),
                "root": false,
                "winner": matches!(&ra.answer.value, epistia::AnswerValue::Choice(w) if *w == id),
            }})
        })
        .collect();
    let edge_els: Vec<Value> = c
        .store()
        .resolved_edges_by_ids(&ra.provenance.edge_ids)
        .await?
        .into_iter()
        .map(|e| {
            json!({"data": {
                "id": e.id,
                "source": e.src,
                "target": e.dst,
                "status": e.status,
                "judge_p": e.judge_p,
                "relation": e.rel_label,
                "rel_body": e.rel_body,
            }})
        })
        .collect();
    let pruned: Vec<Value> = ra
        .pruned
        .iter()
        .map(|id| {
            let n = nodes.iter().find(|n| n.id.as_deref() == Some(id.as_str()));
            json!({"id": id, "label": n.map(|n| n.label.clone()).unwrap_or_default()})
        })
        .collect();
    let a = &ra.answer;
    Ok(json!({
        "answer": {
            "value": match &a.value {
                epistia::AnswerValue::Bool(b) => json!(b),
                epistia::AnswerValue::Choice(w) => json!(w),
                epistia::AnswerValue::Score(s) => json!(s),
            },
            "value_kind": match &a.value {
                epistia::AnswerValue::Bool(_) => "noul",
                epistia::AnswerValue::Choice(_) => "choice",
                epistia::AnswerValue::Score(_) => "score",
            },
            "probability": a.probability, "margin": a.margin,
            "gate": match a.gate { epistia::Gate::Accepted => "accepted", epistia::Gate::BelowMargin => "below_margin" },
            "confidence": a.confidence, "probabilities": a.probabilities,
        },
        "hits": ra.hits.iter().map(hit_json).collect::<Vec<_>>(),
        "pruned": pruned,
        "provenance": {
            "decision_id": ra.provenance.decision_id,
            "state_sha256": ra.provenance.state_sha256,
            "node_count": ra.provenance.node_ids.len(),
            "edge_count": ra.provenance.edge_ids.len(),
        },
        "elements": {"nodes": node_els, "edges": edge_els},
    }))
}

/// V3 uncertain/review inspector: splits `proposed` edges into epistemic bands
/// (`tentative` >= `min_tentative_p`, `low` < `min_tentative_p`, `unjudged`)
/// while retaining `flagged` (= `tentative` + `low`) for backwards compatibility.
pub async fn review_queue(c: &Epistia, ns: &str, margin: f32) -> Value {
    let raw = c
        .store()
        .resolved_edges(ns, &[EdgeStatus::Tentative, EdgeStatus::Proposed], None)
        .await
        .unwrap_or_default();
    let edge_ids: Vec<String> = raw.iter().map(|e| e.id.clone()).collect();
    let corr_map = c
        .store()
        .edge_evidence_for_edges(ns, &edge_ids)
        .await
        .unwrap_or_default();
    let min_tp = c.min_tentative_p();

    let mut flagged = Vec::new();
    let mut tentative = Vec::new();
    let mut low = Vec::new();
    let mut unjudged = Vec::new();
    for e in raw {
        let evidence: Value = e
            .evidence
            .as_deref()
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or(Value::Null);
        let corr = corr_map.get(&e.id).cloned().unwrap_or_default();
        let source_count = corr.len();
        let p = e.judge_p;
        let certainty = epistia::edge_certainty_band(&e.status, p, min_tp);
        let entry = json!({
            "id": e.id,
            "src": e.src, "src_label": e.src_label, "src_kind": e.src_kind, "src_body": e.src_body,
            "dst": e.dst, "dst_label": e.dst_label, "dst_kind": e.dst_kind, "dst_body": e.dst_body,
            "relation": e.rel_label, "rel_body": e.rel_body,
            "judge_p": p,
            "margin": p.map(|p| (p - 0.5).abs()),
            "certainty": certainty,
            "source_count": source_count,
            "corroborations": corr,
            "evidence": evidence,
            "valid_from": e.valid_from,
            "valid_until": e.valid_until,
        });
        match p {
            Some(pv) => {
                flagged.push(entry.clone());
                if pv + 1e-6 >= min_tp as f64 {
                    tentative.push(entry);
                } else {
                    low.push(entry);
                }
            }
            None => unjudged.push(entry),
        }
    }
    json!({
        "flagged": flagged,
        "tentative": tentative,
        "low": low,
        "unjudged": unjudged,
        "margin": margin,
        "min_tentative_p": min_tp,
    })
}

pub async fn stats(c: &Epistia, ns: &str) -> Value {
    let st = c.store().namespace_stats(ns).await.unwrap_or_default();
    let review_edges = c
        .store()
        .resolved_edges(ns, &[EdgeStatus::Tentative, EdgeStatus::Proposed], None)
        .await
        .unwrap_or_default();
    let min_tp = c.min_tentative_p() as f64;
    let mut unjudged_edges = 0usize;
    let mut tentative_edges = 0usize;
    let mut low_edges = 0usize;
    for e in &review_edges {
        match (e.status.as_str(), e.judge_p) {
            ("proposed", None) => unjudged_edges += 1,
            (_, Some(p)) if p + 1e-6 >= min_tp => tentative_edges += 1,
            (_, Some(_)) => low_edges += 1,
            _ => tentative_edges += 1,
        }
    }
    let open_contradictions = c
        .store()
        .open_contradictions(ns)
        .await
        .map(|v| v.len())
        .unwrap_or(0);
    json!({
        "namespace": ns,
        "nodes_by_kind": st.nodes_by_kind,
        "edges_by_status": st.edges_by_status,
        "unjudged_edges": unjudged_edges,
        "tentative_edges": tentative_edges,
        "low_edges": low_edges,
        "open_contradictions": open_contradictions,
        "action_needed": unjudged_edges + open_contradictions,
        "relations": st.relation_nodes,
        "aliases": st.aliases,
        "inverses": st.inverses,
        "contradictions": st.total_contradictions,
        "decisions": st.decisions,
        "sources": st.sources,
    })
}

// ── Schema v9 App State & Soft-Deleted Nodes ("Trash") ────────────────────────

pub async fn app_overview(c: &Epistia, ns: &str) -> Result<Value, Error> {
    let scoped = c.with_namespace(ns);
    let app = scoped.app()?;
    let document_kinds = app.list_document_kinds().await?;
    let threads = app.list_threads().await?;
    let audit_summary = app.audit_summary().await?;
    let mut del_filter = NodeFilter::new().only_deleted(true);
    del_filter.include_metanodes = true;
    let deleted_count = c.store().count_nodes(ns, &del_filter).await?;
    let total_documents: usize = document_kinds.iter().map(|k| k.count).sum();
    let total_messages: usize = threads.iter().map(|t| t.message_count).sum();
    Ok(json!({
        "namespace": ns,
        "document_kinds": document_kinds,
        "total_documents": total_documents,
        "threads": threads,
        "total_messages": total_messages,
        "audit_summary": audit_summary,
        "deleted_count": deleted_count,
    }))
}

pub async fn app_documents(
    c: &Epistia,
    ns: &str,
    kind: &str,
    limit: usize,
    offset: usize,
) -> Result<Value, Error> {
    let scoped = c.with_namespace(ns);
    let documents = scoped
        .app()?
        .list_documents(kind, limit.clamp(1, 500), offset)
        .await?;
    Ok(json!({
        "namespace": ns,
        "kind": kind,
        "documents": documents,
    }))
}

pub async fn app_messages(
    c: &Epistia,
    ns: &str,
    thread_key: &str,
    limit: usize,
    offset: usize,
) -> Result<Value, Error> {
    let scoped = c.with_namespace(ns);
    let messages = scoped
        .app()?
        .list_messages(thread_key, limit.clamp(1, 1000), offset)
        .await?;
    Ok(json!({
        "namespace": ns,
        "thread_key": thread_key,
        "messages": messages,
    }))
}

pub async fn app_audit(
    c: &Epistia,
    ns: &str,
    scope: Option<&str>,
    origin: Option<&str>,
    limit: usize,
    offset: usize,
) -> Result<Value, Error> {
    let scoped = c.with_namespace(ns);
    let app = scoped.app()?;
    let filter = AuditFilter {
        scope: scope.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
        origin: origin.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
        limit: limit.clamp(1, 500),
        offset,
    };
    let summary = app.audit_summary().await?;
    let events = app.list_audit_events(&filter).await?;
    Ok(json!({
        "namespace": ns,
        "summary": summary,
        "events": events,
    }))
}

pub async fn app_audit_markdown(
    c: &Epistia,
    ns: &str,
    scope: Option<&str>,
) -> Result<Value, Error> {
    let scoped = c.with_namespace(ns);
    let clean_scope = scope.map(str::trim).filter(|s| !s.is_empty());
    let markdown = scoped.app()?.export_audit_markdown(clean_scope).await?;
    Ok(json!({
        "namespace": ns,
        "scope": clean_scope,
        "markdown": markdown,
    }))
}

pub async fn app_deleted_nodes(
    c: &Epistia,
    ns: &str,
    limit: usize,
    offset: usize,
) -> Result<Value, Error> {
    let mut filter = NodeFilter::new()
        .only_deleted(true)
        .order_by(NodeOrder::UpdatedDesc)
        .limit(limit.clamp(1, 500))
        .offset(offset);
    filter.include_metanodes = true;
    let total = c.store().count_nodes(ns, &filter).await?;
    let nodes = c.store().query_nodes(ns, &filter).await?;
    Ok(json!({
        "namespace": ns,
        "total": total,
        "nodes": nodes,
    }))
}

pub async fn app_undo(c: &Epistia, ns: &str, actor: &str) -> Result<Value, Error> {
    let scoped = c.with_namespace(ns);
    let app = scoped.app()?;
    let outcome = app.undo_last(actor).await?;
    let summary = app.audit_summary().await?;
    Ok(json!({
        "namespace": ns,
        "performed": outcome.is_some(),
        "outcome": outcome,
        "summary": summary,
    }))
}

pub async fn app_redo(c: &Epistia, ns: &str, actor: &str) -> Result<Value, Error> {
    let scoped = c.with_namespace(ns);
    let app = scoped.app()?;
    let outcome = app.redo_last(actor).await?;
    let summary = app.audit_summary().await?;
    Ok(json!({
        "namespace": ns,
        "performed": outcome.is_some(),
        "outcome": outcome,
        "summary": summary,
    }))
}

pub async fn app_restore_node(c: &Epistia, ns: &str, id: &str) -> Result<Value, Error> {
    let outcome = c.store().restore_node(ns, id).await?;
    if !outcome.restored && !outcome.already_active {
        return Err(Error::Other(format!("node {id} not found in namespace {ns}")));
    }
    Ok(json!({
        "namespace": ns,
        "id": id,
        "outcome": outcome,
    }))
}
