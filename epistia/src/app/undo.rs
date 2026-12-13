//! Generic atomic Undo/Redo engine & Markdown audit exporter built on `GraphStore::apply_batch`
//! and `AppStore`.

use std::collections::{HashMap, HashSet};

use crate::error::{Error, Result};
use crate::model::{
    BatchOp, BatchReport, Edge, EdgeStatus, EdgeUpdate, Node, NodeUpdate, PropsPatch, SlugPatch,
    ValidTimePatch,
};
use crate::temporal::now_utc_iso;
use crate::Epistia;

use super::model::{
    AuditFilter, EdgeSnapshot, GraphStateBundle, NewAuditEvent, NodeAliasSnapshot, NodeSnapshot,
    UndoRedoOutcome,
};
use super::store::AppStore;

/// Capture a serializable snapshot of the specified nodes (including `slug`, `props`, `deleted_at`)
/// and all edges incident to those nodes (plus any `extra_edge_ids`) within `epistia.namespace()`.
pub async fn capture_graph_bundle(
    epistia: &Epistia,
    node_ids: &[String],
    extra_edge_ids: &[String],
) -> Result<GraphStateBundle> {
    let ns = epistia.namespace();
    let store = epistia.store();

    let mut dedup_nodes: Vec<String> = Vec::new();
    let mut seen_n: HashSet<String> = HashSet::new();
    for id in node_ids {
        if seen_n.insert(id.clone()) {
            dedup_nodes.push(id.clone());
        }
    }

    let mut dedup_edges: Vec<String> = Vec::new();
    let mut seen_e: HashSet<String> = HashSet::new();
    for id in extra_edge_ids {
        if seen_e.insert(id.clone()) {
            dedup_edges.push(id.clone());
        }
    }

    let mut nodes: Vec<NodeSnapshot> = store
        .nodes_by_ids(ns, &dedup_nodes)
        .await?
        .into_iter()
        .filter_map(|n| {
            Some(NodeSnapshot {
                id: n.id?,
                kind: n.kind,
                label: n.label,
                slug: n.slug,
                body: n.body,
                confidence: n.confidence,
                source_id: n.source_id,
                layer: n.layer,
                props: n.props,
                deleted_at: n.deleted_at,
                valid_from: n.valid_from,
                valid_until: n.valid_until,
            })
        })
        .collect();
    nodes.sort_by(|a, b| a.id.cmp(&b.id));

    let mut edges: Vec<EdgeSnapshot> = store
        .edges_for_nodes_raw(ns, &dedup_nodes, &dedup_edges)
        .await?
        .into_iter()
        .map(|e| EdgeSnapshot {
            id: e.id,
            src: e.src,
            dst: e.dst,
            rel_id: e.rel_id,
            weight: e.weight,
            judge_p: e.judge_p,
            status: EdgeStatus::parse_str(&e.status).unwrap_or(EdgeStatus::Proposed),
            evidence: e.evidence,
            valid_from: e.valid_from,
            valid_until: e.valid_until,
            layer: e.layer,
            props: e.props,
        })
        .collect();
    edges.sort_by(|a, b| a.id.cmp(&b.id));

    let node_id_set: HashSet<&str> = dedup_nodes.iter().map(String::as_str).collect();
    let mut aliases: Vec<NodeAliasSnapshot> = store
        .list_node_aliases(ns, None)
        .await?
        .into_iter()
        .filter(|a| {
            node_id_set.contains(a.alias_id.as_str())
                || node_id_set.contains(a.canonical_id.as_str())
        })
        .map(|a| NodeAliasSnapshot {
            alias_id: a.alias_id,
            canonical_id: a.canonical_id,
            source_id: a.source_id,
            judge_p: a.judge_p,
            decision_id: a.decision_id,
        })
        .collect();
    aliases.sort_by(|a, b| a.alias_id.cmp(&b.alias_id));

    Ok(GraphStateBundle {
        nodes,
        edges,
        aliases,
    })
}

/// Apply `target` graph state relative to `opposite` state in one atomic `apply_batch` transaction.
async fn apply_graph_bundle(
    epistia: &Epistia,
    target: &GraphStateBundle,
    opposite: &GraphStateBundle,
    reason: &str,
) -> Result<BatchReport> {
    let ns = epistia.namespace();
    let store = epistia.store();

    // Load current state of every referenced node ID (including alias endpoints) in one lookup.
    let mut all_nids: Vec<String> = Vec::new();
    let mut seen = HashSet::new();
    for n in target.nodes.iter().chain(opposite.nodes.iter()) {
        if seen.insert(n.id.clone()) {
            all_nids.push(n.id.clone());
        }
    }
    for a in target.aliases.iter().chain(opposite.aliases.iter()) {
        if seen.insert(a.alias_id.clone()) {
            all_nids.push(a.alias_id.clone());
        }
        if seen.insert(a.canonical_id.clone()) {
            all_nids.push(a.canonical_id.clone());
        }
    }
    let current_nodes: HashMap<String, Node> = store
        .nodes_by_ids(ns, &all_nids)
        .await?
        .into_iter()
        .filter_map(|n| Some((n.id.clone()?, n)))
        .collect();

    // Collect texts requiring embeddings before opening the atomic DB transaction.
    let mut embed_keys: Vec<(String, String, String)> = Vec::new();
    if epistia.embedder().is_some() {
        for snap in &target.nodes {
            if snap.deleted_at.is_some() {
                continue;
            }
            let needs_vec = match current_nodes.get(&snap.id) {
                None => true,
                Some(cur) => {
                    cur.deleted_at.is_some() || cur.label != snap.label || cur.body != snap.body
                }
            };
            if needs_vec {
                embed_keys.push((snap.id.clone(), snap.label.clone(), snap.body.clone()));
            }
        }
    }
    let mut computed_vecs: HashMap<String, Vec<f32>> = HashMap::new();
    if !embed_keys.is_empty() {
        if let Some(emb) = epistia.embedder() {
            let texts: Vec<String> = embed_keys
                .iter()
                .map(|(_, l, b)| epistia.embed_node_text(l, b))
                .collect();
            let vecs = emb.embed(&texts).await?;
            if vecs.len() != embed_keys.len() {
                return Err(Error::Embed(format!(
                    "embedder returned {} vectors for {} undo/redo nodes",
                    vecs.len(),
                    embed_keys.len()
                )));
            }
            for ((id, _, _), v) in embed_keys.into_iter().zip(vecs) {
                computed_vecs.insert(id, v);
            }
        }
    }

    let mut ops: Vec<BatchOp> = Vec::new();
    let mut extra_notes: Vec<String> = Vec::new();
    let target_node_ids: HashSet<&str> = target.nodes.iter().map(|n| n.id.as_str()).collect();

    // Track node IDs whose currently-held slug will be released during this batch
    // (either soft-deleted or updated to a different slug / deleted state).
    let mut freed_node_ids: HashSet<String> = HashSet::new();

    // 1. Soft-delete nodes that exist in `opposite` (e.g. newly created during forward mutation)
    //    but did NOT exist in `target` (do this first so any reclaimed slug is freed cleanly).
    for opp in &opposite.nodes {
        if !target_node_ids.contains(opp.id.as_str()) {
            if let Some(cur) = current_nodes.get(&opp.id) {
                if cur.deleted_at.is_none() {
                    freed_node_ids.insert(opp.id.clone());
                    ops.push(BatchOp::SoftDeleteNode { id: opp.id.clone() });
                }
            }
        }
    }
    for snap in &target.nodes {
        if let Some(cur) = current_nodes.get(&snap.id) {
            if snap.deleted_at.is_some() || cur.slug != snap.slug {
                freed_node_ids.insert(snap.id.clone());
            }
        }
    }

    // 2. Restore / create / update every node in `target`.
    for snap in &target.nodes {
        let cur_opt = current_nodes.get(&snap.id);
        let is_restoring = matches!(cur_opt, Some(cur) if snap.deleted_at.is_none() && cur.deleted_at.is_some());

        // Resolve slug safely against external active nodes created outside the audit log.
        let (create_slug, update_slug) = if snap.deleted_at.is_none() {
            match &snap.slug {
                Some(s) => {
                    if is_restoring && cur_opt.and_then(|c| c.slug.as_deref()) == Some(s.as_str()) {
                        // Let `RestoreNode` inside the atomic transaction either keep `s` or
                        // clear it with a conflict note — avoid re-setting `s` in `UpdateNode`.
                        (Some(s.clone()), SlugPatch::Keep)
                    } else {
                        let external_holder = store
                            .get_node_by_slug(ns, s)
                            .await?
                            .and_then(|n| n.id)
                            .filter(|hid| hid != &snap.id && !freed_node_ids.contains(hid));
                        if let Some(holder_id) = external_holder {
                            extra_notes.push(format!(
                                "Skipped restoring conflicting slug '{s}' on node {} because active node {holder_id} already uses it",
                                snap.id
                            ));
                            (None, SlugPatch::Clear)
                        } else {
                            (Some(s.clone()), SlugPatch::Set(s.clone()))
                        }
                    }
                }
                None => (None, SlugPatch::Clear),
            }
        } else {
            let patch = match &snap.slug {
                Some(s) => SlugPatch::Set(s.clone()),
                None => SlugPatch::Clear,
            };
            (snap.slug.clone(), patch)
        };

        let update = NodeUpdate {
            label: Some(snap.label.clone()),
            body: Some(snap.body.clone()),
            kind: Some(snap.kind.clone()),
            slug: update_slug,
            props: Some(PropsPatch::Replace(snap.props.clone())),
            valid_from: match &snap.valid_from {
                Some(ts) => ValidTimePatch::Set(ts.clone()),
                None => ValidTimePatch::Clear,
            },
            valid_until: match &snap.valid_until {
                Some(ts) => ValidTimePatch::Set(ts.clone()),
                None => ValidTimePatch::Clear,
            },
        };
        let vec = computed_vecs.remove(&snap.id);

        match cur_opt {
            None => {
                let node = Node {
                    id: Some(snap.id.clone()),
                    kind: snap.kind.clone(),
                    label: snap.label.clone(),
                    slug: create_slug,
                    body: snap.body.clone(),
                    confidence: snap.confidence,
                    source_id: snap.source_id.clone(),
                    layer: snap.layer.clone(),
                    props: snap.props.clone(),
                    deleted_at: snap.deleted_at.clone(),
                    valid_from: snap.valid_from.clone(),
                    valid_until: snap.valid_until.clone(),
                };
                ops.push(BatchOp::CreateNode {
                    node,
                    embedding: vec,
                });
            }
            Some(cur) => {
                if snap.deleted_at.is_none() && cur.deleted_at.is_some() {
                    ops.push(BatchOp::RestoreNode {
                        id: snap.id.clone(),
                    });
                    ops.push(BatchOp::UpdateNode {
                        id: snap.id.clone(),
                        update,
                        embedding: vec,
                    });
                } else if snap.deleted_at.is_some() && cur.deleted_at.is_none() {
                    // Soft-delete first so restoring the historical slug on the deleted row
                    // never collides with an active node's partial unique slug index.
                    ops.push(BatchOp::SoftDeleteNode {
                        id: snap.id.clone(),
                    });
                    ops.push(BatchOp::UpdateNode {
                        id: snap.id.clone(),
                        update,
                        embedding: None,
                    });
                } else {
                    let desired_slug = match &update.slug {
                        SlugPatch::Keep => cur.slug.as_deref(),
                        SlugPatch::Set(s) => Some(s.as_str()),
                        SlugPatch::Clear => None,
                    };
                    let unchanged = vec.is_none()
                        && cur.label == snap.label
                        && cur.body == snap.body
                        && cur.kind == snap.kind
                        && cur.slug.as_deref() == desired_slug
                        && cur.props == snap.props
                        && cur.valid_from == snap.valid_from
                        && cur.valid_until == snap.valid_until;
                    if !unchanged {
                        ops.push(BatchOp::UpdateNode {
                            id: snap.id.clone(),
                            update,
                            embedding: vec,
                        });
                    }
                }
            }
        }
    }

    // 3. Reconcile edges (create or restore full edge state including props & judge_p for `target.edges` when changed; reject edges only in `opposite`).
    let target_edge_ids: HashSet<&str> = target.edges.iter().map(|e| e.id.as_str()).collect();
    for esnap in &target.edges {
        if let Some(cur_e) = store.get_edge(ns, &esnap.id).await? {
            let judge_eq = match (cur_e.judge_p, esnap.judge_p) {
                (None, None) => true,
                (Some(a), Some(b)) => (a - b).abs() <= 1e-9,
                _ => false,
            };
            let edge_unchanged = cur_e.status == esnap.status.as_str()
                && (cur_e.weight - esnap.weight).abs() <= 1e-9
                && judge_eq
                && cur_e.evidence == esnap.evidence
                && cur_e.valid_from == esnap.valid_from
                && cur_e.valid_until == esnap.valid_until
                && cur_e.layer == esnap.layer
                && cur_e.props == esnap.props;
            if !edge_unchanged {
                ops.push(BatchOp::UpdateEdge {
                    edge_id: esnap.id.clone(),
                    update: EdgeUpdate {
                        status: Some(esnap.status),
                        weight: Some(esnap.weight),
                        judge_p: Some(esnap.judge_p),
                        evidence: Some(esnap.evidence.clone()),
                        valid_from: Some(esnap.valid_from.clone()),
                        valid_until: Some(esnap.valid_until.clone()),
                        layer: Some(esnap.layer.clone()),
                        props: Some(PropsPatch::Replace(esnap.props.clone())),
                    },
                });
            }
        } else {
            ops.push(BatchOp::AddEdge {
                edge: Edge {
                    id: Some(esnap.id.clone()),
                    src: esnap.src.clone(),
                    rel_id: esnap.rel_id.clone(),
                    dst: esnap.dst.clone(),
                    weight: esnap.weight,
                    status: esnap.status,
                    evidence: esnap.evidence.clone(),
                    valid_from: esnap.valid_from.clone(),
                    valid_until: esnap.valid_until.clone(),
                    layer: esnap.layer.clone(),
                    props: esnap.props.clone(),
                },
            });
            if esnap.judge_p.is_some() {
                ops.push(BatchOp::UpdateEdge {
                    edge_id: esnap.id.clone(),
                    update: EdgeUpdate {
                        judge_p: Some(esnap.judge_p),
                        ..Default::default()
                    },
                });
            }
        }
    }
    for opp_e in &opposite.edges {
        if !target_edge_ids.contains(opp_e.id.as_str())
            && store.get_edge(ns, &opp_e.id).await?.is_some() {
                ops.push(BatchOp::SetEdgeStatus {
                    edge_id: opp_e.id.clone(),
                    status: EdgeStatus::Rejected,
                    reason: Some(reason.to_string()),
                });
            }
    }

    // 4. Reconcile reversible `node_alias` links (unalias first to avoid 1-hop chain collisions, then re-alias).
    let target_alias_map: HashMap<&str, &NodeAliasSnapshot> = target
        .aliases
        .iter()
        .map(|a| (a.alias_id.as_str(), a))
        .collect();
    for opp_a in &opposite.aliases {
        match target_alias_map.get(opp_a.alias_id.as_str()) {
            None => {
                ops.push(BatchOp::UnaliasNode {
                    alias_id: opp_a.alias_id.clone(),
                });
            }
            Some(ta) if ta.canonical_id != opp_a.canonical_id => {
                ops.push(BatchOp::UnaliasNode {
                    alias_id: opp_a.alias_id.clone(),
                });
            }
            _ => {}
        }
    }
    // Determine which node IDs will be active after Steps 1 & 2 so we never attempt
    // to re-link a soft-deleted endpoint (e.g. if an endpoint was soft-deleted out-of-band).
    let target_node_map: HashMap<&str, &NodeSnapshot> =
        target.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let opposite_only_ids: HashSet<&str> = opposite
        .nodes
        .iter()
        .map(|n| n.id.as_str())
        .filter(|id| !target_node_ids.contains(id))
        .collect();
    let will_be_active = |id: &str| -> bool {
        if opposite_only_ids.contains(id) {
            return false;
        }
        if let Some(tsnap) = target_node_map.get(id) {
            return tsnap.deleted_at.is_none();
        }
        current_nodes
            .get(id)
            .is_some_and(|cur| cur.deleted_at.is_none())
    };

    for ta in &target.aliases {
        if !will_be_active(&ta.alias_id) || !will_be_active(&ta.canonical_id) {
            extra_notes.push(format!(
                "Skipped restoring node_alias {} -> {} because one endpoint is soft-deleted",
                ta.alias_id, ta.canonical_id
            ));
            continue;
        }
        ops.push(BatchOp::AliasNode {
            alias_id: ta.alias_id.clone(),
            canonical_id: ta.canonical_id.clone(),
            source_id: ta.source_id.clone(),
            judge_p: ta.judge_p,
            decision_id: ta.decision_id.clone(),
        });
    }

    let mut report = store.apply_batch(ns, ops).await?;
    report.notes.extend(extra_notes);
    Ok(report)
}

/// Atomically undo the most recent undoable audit event in `epistia.namespace()`.
/// Returns `Ok(None)` if nothing is undoable.
pub async fn undo_last(epistia: &Epistia, actor: &str) -> Result<Option<UndoRedoOutcome>> {
    let app = epistia
        .app_store()
        .ok_or_else(|| Error::Other("AppStore not configured on this Epistia instance".into()))?;
    let ns = epistia.namespace();
    let Some(ev) = app.next_undoable_event(ns).await? else {
        return Ok(None);
    };
    let report = apply_graph_bundle(
        epistia,
        &ev.before,
        &ev.after,
        &format!("undo:{}", ev.id),
    )
    .await?;
    let now = now_utc_iso();
    app.mark_event_undone(ns, &ev.id, &now).await?;
    let trail = app
        .record_audit_event(
            ns,
            NewAuditEvent {
                scope: ev.scope.clone(),
                actor: actor.to_string(),
                origin: "undo".to_string(),
                action: format!("undo:{}", ev.action),
                summary: format!("Undo: {}", ev.summary),
                target_ids: ev.target_ids.clone(),
                meta_json: serde_json::json!({ "undone_event_id": ev.id }),
                before: ev.after.clone(),
                after: ev.before.clone(),
                undoable: false,
                linked_event_id: Some(ev.id.clone()),
            },
        )
        .await?;

    Ok(Some(UndoRedoOutcome {
        target_event_id: ev.id,
        audit_event_id: trail.id,
        summary: ev.summary,
        scope: ev.scope,
        batch_report: report,
    }))
}

/// Atomically redo the next eligible undone audit event in `epistia.namespace()`.
/// Returns `Ok(None)` if nothing is redoable.
pub async fn redo_last(epistia: &Epistia, actor: &str) -> Result<Option<UndoRedoOutcome>> {
    let app = epistia
        .app_store()
        .ok_or_else(|| Error::Other("AppStore not configured on this Epistia instance".into()))?;
    let ns = epistia.namespace();
    let Some(ev) = app.next_redoable_event(ns).await? else {
        return Ok(None);
    };
    let report = apply_graph_bundle(
        epistia,
        &ev.after,
        &ev.before,
        &format!("redo:{}", ev.id),
    )
    .await?;
    let now = now_utc_iso();
    app.mark_event_redone(ns, &ev.id, &now).await?;
    let trail = app
        .record_audit_event(
            ns,
            NewAuditEvent {
                scope: ev.scope.clone(),
                actor: actor.to_string(),
                origin: "redo".to_string(),
                action: format!("redo:{}", ev.action),
                summary: format!("Redo: {}", ev.summary),
                target_ids: ev.target_ids.clone(),
                meta_json: serde_json::json!({ "redone_event_id": ev.id }),
                before: ev.before.clone(),
                after: ev.after.clone(),
                undoable: false,
                linked_event_id: Some(ev.id.clone()),
            },
        )
        .await?;

    Ok(Some(UndoRedoOutcome {
        target_event_id: ev.id,
        audit_event_id: trail.id,
        summary: ev.summary,
        scope: ev.scope,
        batch_report: report,
    }))
}

/// Render a clean Markdown audit log for `namespace` (optionally scoped to one workflow `scope`).
pub async fn export_audit_markdown(
    app: &dyn AppStore,
    namespace: &str,
    scope: Option<&str>,
) -> Result<String> {
    let mut filter = AuditFilter::new().limit(5_000);
    if let Some(sc) = scope.map(str::trim).filter(|s| !s.is_empty()) {
        filter.scope = Some(sc.to_string());
    }
    let mut events = app.list_audit_events(namespace, &filter).await?;
    events.reverse(); // chronological order in exported log

    let mut out = String::new();
    match scope.map(str::trim).filter(|s| !s.is_empty()) {
        Some(sc) => out.push_str(&format!("# Audit Log — `{namespace}` (scope: `{sc}`)\n\n")),
        None => out.push_str(&format!("# Audit Log — `{namespace}`\n\n")),
    }
    if events.is_empty() {
        out.push_str("_No audit events recorded._\n");
        return Ok(out);
    }
    out.push_str("| Seq | Timestamp | Scope | Origin | Actor | Action | Summary | State |\n");
    out.push_str("|---:|---|---|---|---|---|---|---|\n");
    for ev in events {
        let state = if ev.undone_at.is_some() {
            if ev.redo_invalidated {
                "undone (invalidated)"
            } else {
                "undone"
            }
        } else if ev.redone_at.is_some() {
            "active (redone)"
        } else {
            "active"
        };
        let esc = |s: &str| s.replace('|', "\\|").replace('\n', " ");
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | `{}` | {} | {} |\n",
            ev.seq,
            esc(&ev.created_at),
            esc(&ev.scope),
            esc(&ev.origin),
            esc(&ev.actor),
            esc(&ev.action),
            esc(&ev.summary),
            state,
        ));
    }
    Ok(out)
}
