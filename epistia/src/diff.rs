//! Deterministic, 0-LLM bi-temporal versioned source ingestion (`diff_upsert_source`).
//!
//! Host applications that manage structured, versioned source catalogs (e.g. versioned
//! specifications, policies, schemas, or reference records) can push a new snapshot at
//! `effective_at` and let Epistia compute the exact node and edge diff:
//! - Identical payload SHA-256 -> immediate no-op (`unchanged: true`, 0 writes, 0 embeddings).
//! - Unchanged nodes -> 0 writes, 0 embeddings.
//! - Props-only node updates -> metadata update only, **0 embedder calls**.
//! - Label/body node updates -> updated in place (reusing UUID), re-embedded if an embedder is configured.
//! - Unchanged edges -> kept active, evidence provenance migrated to the new source version.
//! - Removed or modified edges -> bi-temporally closed (`status = 'superseded'`, `valid_until = effective_at`)
//!   unless corroborated by another independent source.
//! - Added edges -> inserted with `valid_from = effective_at` and linked `edge_evidence`.
//!
//! Returns a structured [`DiffReport`] with `affected_node_ids`, `added_edge_ids`, and
//! `superseded_edge_ids` that feeds directly into downstream impact traversal.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};
use crate::model::{Edge, EdgeEvidenceInput, EdgeStatus, EdgeUpdate, Node, NodeUpdate, PropsPatch};
use crate::temporal::normalize_timestamp;
use crate::Epistia;

/// Deterministic node specification within a [`SourceVersionInput`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VersionedNodeSpec {
    /// Stable deterministic slug used to match the same logical entity across versions.
    pub slug: String,
    pub kind: String,
    pub label: String,
    pub body: String,
    #[serde(default)]
    pub props: Option<Value>,
    /// Optional start character offset inside `SourceVersionInput.payload` for mention provenance.
    #[serde(default)]
    pub char_start: Option<i64>,
    /// Optional end character offset inside `SourceVersionInput.payload` for mention provenance.
    #[serde(default)]
    pub char_end: Option<i64>,
}

/// Deterministic edge specification within a [`SourceVersionInput`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VersionedEdgeSpec {
    /// Slug of the source node (must appear in `SourceVersionInput.nodes` or already exist in the namespace).
    pub src_slug: String,
    pub rel_label: String,
    #[serde(default)]
    pub rel_body: Option<String>,
    /// Slug of the destination node (must appear in `SourceVersionInput.nodes` or already exist in the namespace).
    pub dst_slug: String,
    /// Edge status for newly added edges (default `Confirmed` for deterministic catalogs).
    #[serde(default = "default_confirmed")]
    pub status: EdgeStatus,
    #[serde(default)]
    pub section: Option<String>,
    #[serde(default)]
    pub quote: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
    /// Optional structured edge qualifiers stored in `edge.props` (Schema v10).
    #[serde(default)]
    pub props: Option<Value>,
}

fn default_confirmed() -> EdgeStatus {
    EdgeStatus::Confirmed
}

fn default_base_layer() -> String {
    "base".to_string()
}

/// Complete structured snapshot of a versioned source document at `effective_at`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceVersionInput {
    pub source_uri: String,
    #[serde(default)]
    pub mime: Option<String>,
    pub payload: String,
    /// ISO-8601 effective date/timestamp (e.g. `"2026-01-01"`). Used as `valid_from`
    /// for added edges and `valid_until` for superseded edges.
    pub effective_at: String,
    /// Target overlay layer (default `"base"`).
    #[serde(default = "default_base_layer")]
    pub layer: String,
    #[serde(default)]
    pub nodes: Vec<VersionedNodeSpec>,
    #[serde(default)]
    pub edges: Vec<VersionedEdgeSpec>,
}

/// Structured diff and impact summary returned by [`Epistia::diff_upsert_source`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffReport {
    pub source_id: String,
    pub previous_source_id: Option<String>,
    pub source_uri: String,
    pub layer: String,
    pub effective_at: String,
    pub unchanged: bool,
    pub nodes_created: usize,
    pub nodes_updated: usize,
    pub nodes_props_only: usize,
    pub nodes_unchanged: usize,
    pub edges_added: usize,
    pub edges_unchanged: usize,
    #[serde(default)]
    pub edges_props_updated: usize,
    pub edges_superseded: usize,
    pub edges_recomputed: usize,
    /// Unique IDs of created/updated nodes plus endpoints of added/superseded edges.
    pub affected_node_ids: Vec<String>,
    pub added_edge_ids: Vec<String>,
    pub superseded_edge_ids: Vec<String>,
}

fn sha256_hex(payload: &str) -> String {
    let mut h = Sha256::new();
    h.update(payload.as_bytes());
    format!("{:x}", h.finalize())
}

fn push_unique(vec: &mut Vec<String>, seen: &mut HashSet<String>, id: &str) {
    if !id.is_empty() && seen.insert(id.to_string()) {
        vec.push(id.to_string());
    }
}

/// Execute deterministic 0-LLM bi-temporal version sync for `input` in `epistia`'s active namespace.
pub async fn diff_upsert_source(
    epistia: &Epistia,
    input: SourceVersionInput,
) -> Result<DiffReport> {
    let ns = epistia.namespace().to_string();
    let uri = input.source_uri.trim().to_string();
    if uri.is_empty() {
        return Err(Error::Other("SourceVersionInput.source_uri must not be empty".into()));
    }
    let effective_at = normalize_timestamp(&input.effective_at)?;
    let layer = if input.layer.trim().is_empty() {
        "base".to_string()
    } else {
        input.layer.trim().to_ascii_lowercase()
    };

    if epistia.store().layer_is_readonly(&ns, &layer).await? {
        return Err(Error::Other(format!(
            "cannot diff-upsert into read-only layer '{layer}'"
        )));
    }

    let new_sha = sha256_hex(&input.payload);
    let previous = epistia.store().find_latest_source_by_uri(&ns, &uri).await?;
    if let Some((prev_id, prev_sha, _)) = &previous {
        if prev_sha == &new_sha {
            return Ok(DiffReport {
                source_id: prev_id.clone(),
                previous_source_id: Some(prev_id.clone()),
                source_uri: uri,
                layer,
                effective_at,
                unchanged: true,
                nodes_created: 0,
                nodes_updated: 0,
                nodes_props_only: 0,
                nodes_unchanged: input.nodes.len(),
                edges_added: 0,
                edges_unchanged: input.edges.len(),
                edges_props_updated: 0,
                edges_superseded: 0,
                edges_recomputed: 0,
                affected_node_ids: Vec::new(),
                added_edge_ids: Vec::new(),
                superseded_edge_ids: Vec::new(),
            });
        }
    }
    let previous_source_id = previous.map(|(id, _, _)| id);

    // 1. Register new source snapshot
    let new_source_id = epistia
        .store()
        .add_source(&uri, input.mime.as_deref(), &input.payload)
        .await?;

    // 2. Deterministic node upsert by slug (0 embedder calls when label+body are unchanged)
    let mut slug_to_id: HashMap<String, String> = HashMap::new();
    let mut affected_node_ids: Vec<String> = Vec::new();
    let mut seen_affected: HashSet<String> = HashSet::new();
    let mut nodes_created = 0usize;
    let mut nodes_updated = 0usize;
    let mut nodes_props_only = 0usize;
    let mut nodes_unchanged = 0usize;

    for spec in &input.nodes {
        let slug = spec.slug.trim();
        if slug.is_empty() {
            return Err(Error::Other("VersionedNodeSpec.slug must not be empty".into()));
        }
        let existing = epistia.store().get_node_by_slug(&ns, slug).await?;
        let node_id = if let Some(ex) = existing {
            let ex_id = ex.id.clone().unwrap_or_default();
            let text_changed = ex.label != spec.label || ex.body != spec.body || ex.kind != spec.kind;
            let props_changed = ex.props != spec.props;

            if !text_changed && !props_changed {
                nodes_unchanged += 1;
            } else if !text_changed && props_changed {
                let u = NodeUpdate {
                    props: Some(PropsPatch::Replace(spec.props.clone())),
                    ..Default::default()
                };
                epistia.store().update_node(&ns, &ex_id, &u).await?;
                nodes_props_only += 1;
                push_unique(&mut affected_node_ids, &mut seen_affected, &ex_id);
            } else {
                let u = NodeUpdate {
                    label: Some(spec.label.clone()),
                    body: Some(spec.body.clone()),
                    kind: Some(spec.kind.clone()),
                    props: if props_changed {
                        Some(PropsPatch::Replace(spec.props.clone()))
                    } else {
                        None
                    },
                    ..Default::default()
                };
                if let Some(emb) = epistia.embedder() {
                    let embed_text = epistia.embed_node_text(&spec.label, &spec.body);
                    let vec = emb.embed(&[embed_text]).await?;
                    if let Some(v) = vec.into_iter().next() {
                        epistia
                            .store()
                            .update_node_with_vector(&ns, &ex_id, &u, Some(&v))
                            .await?;
                    } else {
                        epistia.store().update_node(&ns, &ex_id, &u).await?;
                    }
                } else {
                    epistia.store().update_node(&ns, &ex_id, &u).await?;
                }
                nodes_updated += 1;
                push_unique(&mut affected_node_ids, &mut seen_affected, &ex_id);
            }
            ex_id
        } else {
            let mut node = Node::new(&spec.kind, &spec.label, &spec.body)
                .slug(slug)
                .layer(&layer);
            if let Some(p) = &spec.props {
                node = node.props(p.clone());
            }
            let new_id = epistia.add_node(node).await?;
            nodes_created += 1;
            push_unique(&mut affected_node_ids, &mut seen_affected, &new_id);
            new_id
        };

        slug_to_id.insert(slug.to_string(), node_id.clone());
        if let (Some(cs), Some(ce)) = (spec.char_start, spec.char_end) {
            if cs >= 0 && ce >= cs {
                epistia
                    .store()
                    .add_mention(&node_id, &new_source_id, cs, ce)
                    .await?;
            }
        }
    }

    // Resolve all desired edge endpoints (allowing references to already-existing slugs too)
    struct ResolvedDesiredEdge {
        src_id: String,
        rel_label: String,
        rel_label_low: String,
        rel_body: String,
        dst_id: String,
        status: EdgeStatus,
        section: Option<String>,
        quote: Option<String>,
        note: Option<String>,
        props: Option<Value>,
    }

    let mut desired_edges: Vec<ResolvedDesiredEdge> = Vec::with_capacity(input.edges.len());
    for es in &input.edges {
        let src_id = resolve_slug(epistia, &ns, &mut slug_to_id, &es.src_slug).await?;
        let dst_id = resolve_slug(epistia, &ns, &mut slug_to_id, &es.dst_slug).await?;
        let rel_label = es.rel_label.trim().to_string();
        if rel_label.is_empty() {
            return Err(Error::Other("VersionedEdgeSpec.rel_label must not be empty".into()));
        }
        if let Some(p) = &es.props {
            crate::model::validate_props_object(p)?;
        }
        desired_edges.push(ResolvedDesiredEdge {
            src_id,
            rel_label_low: rel_label.to_ascii_lowercase(),
            rel_label,
            rel_body: es
                .rel_body
                .clone()
                .unwrap_or_else(|| format!("Deterministic relation '{}'", es.rel_label.trim())),
            dst_id,
            status: es.status,
            section: es.section.clone(),
            quote: es.quote.clone(),
            note: es.note.clone(),
            props: es.props.clone(),
        });
    }

    // 3. Diff against previous version's active edges in `(ns, layer)`
    let mut matched_desired: HashSet<usize> = HashSet::new();
    let mut edges_unchanged = 0usize;
    let mut edges_props_updated = 0usize;
    let mut edges_superseded = 0usize;
    let mut edges_recomputed = 0usize;
    let mut superseded_edge_ids: Vec<String> = Vec::new();

    if let Some(prev_sid) = &previous_source_id {
        let active_edges = epistia
            .store()
            .resolved_edges(
                &ns,
                &[EdgeStatus::Confirmed, EdgeStatus::Tentative, EdgeStatus::Proposed],
                None,
            )
            .await?;
        let layer_edges: Vec<_> = active_edges
            .into_iter()
            .filter(|e| e.layer.eq_ignore_ascii_case(&layer))
            .collect();
        let layer_edge_ids: Vec<String> = layer_edges.iter().map(|e| e.id.clone()).collect();
        let ev_map = if layer_edge_ids.is_empty() {
            HashMap::new()
        } else {
            epistia
                .store()
                .edge_evidence_for_edges(&ns, &layer_edge_ids)
                .await?
        };

        // Map (src_id, rel_label_low, dst_id) -> list of desired indices
        let mut desired_by_key: HashMap<(String, String, String), Vec<usize>> = HashMap::new();
        for (idx, de) in desired_edges.iter().enumerate() {
            desired_by_key
                .entry((de.src_id.clone(), de.rel_label_low.clone(), de.dst_id.clone()))
                .or_default()
                .push(idx);
        }

        // Identify edges backed by `prev_sid`: keep unchanged ones alive by attaching `new_source_id`
        // evidence BEFORE calling `invalidate_source_evidence`, and track sole-source removals.
        let mut will_supersede: Vec<(String, String, String)> = Vec::new();
        for e in &layer_edges {
            let Some(ev_rows) = ev_map.get(&e.id) else {
                continue;
            };
            let Some(prev_ev) = ev_rows.iter().find(|r| r.source_id == *prev_sid) else {
                continue;
            };
            let key = (
                e.src.clone(),
                e.rel_label.trim().to_ascii_lowercase(),
                e.dst.clone(),
            );
            let mut kept_idx: Option<usize> = None;
            if let Some(candidates) = desired_by_key.get(&key) {
                for &idx in candidates {
                    if matched_desired.contains(&idx) {
                        continue;
                    }
                    let de = &desired_edges[idx];
                    if prev_ev.quote == de.quote && prev_ev.note == de.note {
                        kept_idx = Some(idx);
                        break;
                    }
                }
            }

            if let Some(idx) = kept_idx {
                matched_desired.insert(idx);
                let de = &desired_edges[idx];
                epistia
                    .store()
                    .upsert_edge_evidence(
                        &ns,
                        EdgeEvidenceInput {
                            edge_id: e.id.clone(),
                            source_id: new_source_id.clone(),
                            section: de.section.clone(),
                            quote: de.quote.clone(),
                            note: de.note.clone(),
                        },
                    )
                    .await?;
                if e.props != de.props {
                    epistia
                        .store()
                        .update_edge(&ns, &e.id, &EdgeUpdate::replace_props(de.props.clone()))
                        .await?;
                    edges_props_updated += 1;
                    push_unique(&mut affected_node_ids, &mut seen_affected, &e.src);
                    push_unique(&mut affected_node_ids, &mut seen_affected, &e.dst);
                } else {
                    edges_unchanged += 1;
                }
            } else {
                let has_other_source = ev_rows.iter().any(|r| r.source_id != *prev_sid);
                if !has_other_source {
                    will_supersede.push((e.id.clone(), e.src.clone(), e.dst.clone()));
                }
            }
        }

        // Atomically detach `prev_sid` evidence and bi-temporally close sole-source removed/changed edges
        let (_ev_removed, sup_cnt, recomp_cnt) = epistia
            .store()
            .invalidate_source_evidence(
                &ns,
                prev_sid,
                &layer,
                None,
                &effective_at,
                &new_source_id,
                epistia.corroboration_alpha(),
                epistia.default_margin(),
            )
            .await?;
        edges_superseded = sup_cnt;
        edges_recomputed = recomp_cnt;
        for (eid, src, dst) in will_supersede {
            superseded_edge_ids.push(eid);
            push_unique(&mut affected_node_ids, &mut seen_affected, &src);
            push_unique(&mut affected_node_ids, &mut seen_affected, &dst);
        }
    }

    // 4. Insert newly added (or modified) edges with `valid_from = effective_at`
    let mut added_edge_ids: Vec<String> = Vec::new();
    let mut rel_cache: HashMap<String, String> = HashMap::new();
    for (idx, de) in desired_edges.into_iter().enumerate() {
        if matched_desired.contains(&idx) {
            continue;
        }
        let rel_id = if let Some(id) = rel_cache.get(&de.rel_label_low) {
            id.clone()
        } else if let Some(existing_rel) = epistia
            .store()
            .find_relation_by_label(&ns, &de.rel_label)
            .await?
        {
            rel_cache.insert(de.rel_label_low.clone(), existing_rel.clone());
            existing_rel
        } else {
            let id = epistia.relation(&de.rel_label, &de.rel_body).await?;
            rel_cache.insert(de.rel_label_low.clone(), id.clone());
            id
        };
        let mut edge = Edge::proposed(&de.src_id, &rel_id, &de.dst_id)
            .layer(&layer)
            .valid_from(&effective_at);
        edge.status = de.status;
        edge.props = de.props;
        if de.quote.is_some() || de.note.is_some() {
            edge.evidence = Some(
                serde_json::json!({
                    "section": de.section,
                    "quote": de.quote,
                    "note": de.note,
                })
                .to_string(),
            );
        }
        let eid = epistia.add_edge(edge).await?;
        epistia
            .store()
            .upsert_edge_evidence(
                &ns,
                EdgeEvidenceInput {
                    edge_id: eid.clone(),
                    source_id: new_source_id.clone(),
                    section: de.section,
                    quote: de.quote,
                    note: de.note,
                },
            )
            .await?;
        added_edge_ids.push(eid);
        push_unique(&mut affected_node_ids, &mut seen_affected, &de.src_id);
        push_unique(&mut affected_node_ids, &mut seen_affected, &de.dst_id);
    }

    let edges_added = added_edge_ids.len();
    Ok(DiffReport {
        source_id: new_source_id,
        previous_source_id,
        source_uri: uri,
        layer,
        effective_at,
        unchanged: false,
        nodes_created,
        nodes_updated,
        nodes_props_only,
        nodes_unchanged,
        edges_added,
        edges_unchanged,
        edges_props_updated,
        edges_superseded,
        edges_recomputed,
        affected_node_ids,
        added_edge_ids,
        superseded_edge_ids,
    })
}

async fn resolve_slug(
    epistia: &Epistia,
    ns: &str,
    cache: &mut HashMap<String, String>,
    raw_slug: &str,
) -> Result<String> {
    let slug = raw_slug.trim();
    if slug.is_empty() {
        return Err(Error::Other("VersionedEdgeSpec endpoint slug must not be empty".into()));
    }
    if let Some(id) = cache.get(slug) {
        return Ok(id.clone());
    }
    let node = epistia
        .store()
        .get_node_by_slug(ns, slug)
        .await?
        .ok_or_else(|| {
            Error::Other(format!(
                "VersionedEdgeSpec references unknown node slug '{slug}' in namespace '{ns}'"
            ))
        })?;
    let id = node.id.unwrap_or_default();
    cache.insert(slug.to_string(), id.clone());
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::Embedder;
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct CountingEmbedder(Arc<AtomicUsize>);

    #[async_trait]
    impl Embedder for CountingEmbedder {
        fn model(&self) -> &str {
            "counting-test"
        }
        fn dim(&self) -> usize {
            4
        }
        async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            self.0.fetch_add(texts.len(), Ordering::SeqCst);
            Ok(texts.iter().map(|_| vec![0.5, 0.5, 0.5, 0.5]).collect())
        }
    }

    #[tokio::test]
    async fn deterministic_diff_upsert_source_tracks_versions_bitemporally_with_zero_waste_embeddings() {
        let embed_calls = Arc::new(AtomicUsize::new(0));
        let c = Epistia::builder()
            .sqlite(":memory:")
            .namespace("ver")
            .embedder(CountingEmbedder(Arc::clone(&embed_calls)))
            .build()
            .await
            .unwrap();

        // v1 at 2025-01-01: A, B, D + edges A->B and A->D
        let v1 = SourceVersionInput {
            source_uri: "catalog://spec/main".into(),
            mime: Some("text/plain".into()),
            payload: "v1: A links to B and D.".into(),
            effective_at: "2025-01-01".into(),
            layer: "base".into(),
            nodes: vec![
                VersionedNodeSpec {
                    slug: "n-a".into(),
                    kind: "article".into(),
                    label: "Article A".into(),
                    body: "Original A".into(),
                    props: Some(serde_json::json!({"ver": 1})),
                    char_start: Some(4),
                    char_end: Some(22),
                },
                VersionedNodeSpec {
                    slug: "n-b".into(),
                    kind: "article".into(),
                    label: "Article B".into(),
                    body: "Original B".into(),
                    props: Some(serde_json::json!({"ver": 1})),
                    char_start: None,
                    char_end: None,
                },
                VersionedNodeSpec {
                    slug: "n-d".into(),
                    kind: "article".into(),
                    label: "Article D".into(),
                    body: "Legacy D".into(),
                    props: None,
                    char_start: None,
                    char_end: None,
                },
            ],
            edges: vec![
                VersionedEdgeSpec {
                    src_slug: "n-a".into(),
                    rel_label: "cites".into(),
                    rel_body: Some("Cites".into()),
                    dst_slug: "n-b".into(),
                    status: EdgeStatus::Confirmed,
                    section: Some("s1".into()),
                    quote: Some("A links to B".into()),
                    note: None,
                    props: Some(serde_json::json!({"scope": "v1"})),
                },
                VersionedEdgeSpec {
                    src_slug: "n-a".into(),
                    rel_label: "cites".into(),
                    rel_body: Some("Cites".into()),
                    dst_slug: "n-d".into(),
                    status: EdgeStatus::Confirmed,
                    section: Some("s1".into()),
                    quote: Some("A links to D".into()),
                    note: None,
                    props: None,
                },
            ],
        };
        let r1 = c.diff_upsert_source(v1.clone()).await.unwrap();
        assert!(!r1.unchanged);
        assert_eq!(r1.nodes_created, 3);
        assert_eq!(r1.edges_added, 2);
        let embeds_after_v1 = embed_calls.load(Ordering::SeqCst);

        // Identical payload -> immediate no-op (0 writes, 0 embedder calls)
        let r1_dup = c.diff_upsert_source(v1).await.unwrap();
        assert!(r1_dup.unchanged);
        assert_eq!(embed_calls.load(Ordering::SeqCst), embeds_after_v1);

        // v2 at 2026-01-01:
        // - n-a unchanged (0 embeds)
        // - n-b props-only changed (0 embeds!)
        // - n-c newly created (1 embed)
        // - edge A->B unchanged, edge A->D removed (superseded valid_until=2026-01-01), edge A->C added
        let v2 = SourceVersionInput {
            source_uri: "catalog://spec/main".into(),
            mime: Some("text/plain".into()),
            payload: "v2: A links to B and C.".into(),
            effective_at: "2026-01-01".into(),
            layer: "base".into(),
            nodes: vec![
                VersionedNodeSpec {
                    slug: "n-a".into(),
                    kind: "article".into(),
                    label: "Article A".into(),
                    body: "Original A".into(),
                    props: Some(serde_json::json!({"ver": 1})),
                    char_start: Some(4),
                    char_end: Some(22),
                },
                VersionedNodeSpec {
                    slug: "n-b".into(),
                    kind: "article".into(),
                    label: "Article B".into(),
                    body: "Original B".into(),
                    props: Some(serde_json::json!({"ver": 2})),
                    char_start: None,
                    char_end: None,
                },
                VersionedNodeSpec {
                    slug: "n-c".into(),
                    kind: "article".into(),
                    label: "Article C".into(),
                    body: "Brand new C".into(),
                    props: Some(serde_json::json!({"ver": 2})),
                    char_start: None,
                    char_end: None,
                },
            ],
            edges: vec![
                VersionedEdgeSpec {
                    src_slug: "n-a".into(),
                    rel_label: "cites".into(),
                    rel_body: Some("Cites".into()),
                    dst_slug: "n-b".into(),
                    status: EdgeStatus::Confirmed,
                    section: Some("s1".into()),
                    quote: Some("A links to B".into()),
                    note: None,
                    props: Some(serde_json::json!({"scope": "v1"})),
                },
                VersionedEdgeSpec {
                    src_slug: "n-a".into(),
                    rel_label: "cites".into(),
                    rel_body: Some("Cites".into()),
                    dst_slug: "n-c".into(),
                    status: EdgeStatus::Confirmed,
                    section: Some("s1".into()),
                    quote: Some("A links to C".into()),
                    note: None,
                    props: None,
                },
            ],
        };
        let r2 = c.diff_upsert_source(v2).await.unwrap();
        assert!(!r2.unchanged);
        assert_eq!(r2.nodes_unchanged, 1);
        assert_eq!(r2.nodes_props_only, 1);
        assert_eq!(r2.nodes_created, 1);
        assert_eq!(r2.nodes_updated, 0);
        assert_eq!(r2.edges_unchanged, 1);
        assert_eq!(r2.edges_superseded, 1);
        assert_eq!(r2.edges_added, 1);
        assert_eq!(r2.superseded_edge_ids.len(), 1);
        assert_eq!(r2.added_edge_ids.len(), 1);
        assert!(
            embed_calls.load(Ordering::SeqCst) == embeds_after_v1 + 1,
            "only newly created n-c should trigger an embedding call"
        );

        // Bi-temporal point-in-time check:
        // as_of 2025-06-01 -> sees A->B and superseded A->D (valid_until 2026-01-01 > 2025-06-01), NOT A->C
        let edges_2025 = c
            .store()
            .resolved_edges("ver", &[EdgeStatus::Confirmed, EdgeStatus::Superseded], Some("2025-06-01"))
            .await
            .unwrap();
        let dsts_2025: HashSet<String> = edges_2025.into_iter().map(|e| e.dst_label).collect();
        assert!(dsts_2025.contains("Article B"));
        assert!(dsts_2025.contains("Article D"));
        assert!(!dsts_2025.contains("Article C"));

        // as_of 2026-06-01 -> sees A->B and A->C, NOT superseded A->D!
        let edges_2026 = c
            .store()
            .resolved_edges("ver", &[EdgeStatus::Confirmed], Some("2026-06-01"))
            .await
            .unwrap();
        let dsts_2026: HashSet<String> = edges_2026.into_iter().map(|e| e.dst_label).collect();
        assert!(dsts_2026.contains("Article B"));
        assert!(dsts_2026.contains("Article C"));
        assert!(!dsts_2026.contains("Article D"));
    }
}
