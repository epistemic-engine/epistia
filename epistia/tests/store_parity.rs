//! Backend-agnostic parity test suite running the EXACT same GraphStore + AppStore
//! behavioral assertions on both `SqliteStore` and `PostgresStore` (`pgvector`).
//!
//! - `sqlite_parity_full_suite` always runs offline.
//! - `postgres_parity_full_suite` runs when compiled with `--features postgres`
//!   and `EPISTIA_TEST_POSTGRES_URL` is set (e.g. local Podman or CI `pgvector/pgvector:pg17`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use epistia::app::{AppDocumentInput, AuditFilter, NewAuditEvent};
use epistia::{
    BatchOp, Epistia, Edge, EdgeEvidenceInput, EdgeStatus, Embedder, ExpandOpts, LayerMeta, Node,
    NodeFilter, NodeOrder, NodeUpdate, PropFilter, RecallOpts,
};
use serde_json::json;

struct CountingEmbedder {
    dim: usize,
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl Embedder for CountingEmbedder {
    fn model(&self) -> &str {
        "parity-mock-embed"
    }
    fn dim(&self) -> usize {
        self.dim
    }
    async fn embed(&self, texts: &[String]) -> epistia::Result<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(texts
            .iter()
            .map(|t| {
                let l = t.to_lowercase();
                let mut v = vec![0.05f32; self.dim];
                if l.contains("postgres") || l.contains("database") || l.contains("sql") {
                    v[0] = 0.98;
                }
                if l.contains("solar") || l.contains("energy") || l.contains("tax") {
                    v[1] = 0.98;
                }
                if l.contains("rust") || l.contains("compiler") {
                    v[2] = 0.98;
                }
                if l.contains("alpha") {
                    v[3] = 0.98;
                }
                v
            })
            .collect())
    }
}

async fn run_full_parity_suite(c: &Epistia, embed_calls: &AtomicUsize) {
    // ── 1. Nodes, slugs, props, 0-embed metadata updates ─────────────────────
    let n1 = c
        .add_node(
            Node::new("concept", "PostgreSQL Engine", "Relational database with pgvector support.")
                .slug("pg-engine")
                .props(json!({
                    "tier": "prod",
                    "port": 5432,
                    "archived": false,
                    "valid_from": "2025-01-01"
                })),
        )
        .await
        .unwrap();
    let calls_after_n1 = embed_calls.load(Ordering::SeqCst);
    assert_eq!(calls_after_n1, 1);

    // Direct slug lookup
    let by_slug = c.get_node_by_slug("pg-engine").await.unwrap().unwrap();
    assert_eq!(by_slug.id.as_deref(), Some(n1.as_str()));
    assert_eq!(by_slug.props.as_ref().unwrap()["port"], 5432);

    // Props RFC 7396 merge + slug clear = 0 embedder calls
    c.update_node(
        &n1,
        NodeUpdate::merge_props(json!({ "tier": "primary", "archived": null, "version": 17 }))
            .with_clear_slug(),
    )
    .await
    .unwrap();
    assert_eq!(embed_calls.load(Ordering::SeqCst), calls_after_n1);
    assert!(c.get_node_by_slug("pg-engine").await.unwrap().is_none());
    let updated_n1 = c.store().get_node(c.namespace(), &n1).await.unwrap().unwrap();
    assert_eq!(updated_n1.props.as_ref().unwrap()["tier"], "primary");
    assert_eq!(updated_n1.props.as_ref().unwrap()["version"], 17);
    assert!(updated_n1.props.as_ref().unwrap().get("archived").is_none());

    // Restore slug
    c.update_node(&n1, NodeUpdate::set_slug("pg-engine"))
        .await
        .unwrap();
    assert!(c.get_node_by_slug("pg-engine").await.unwrap().is_some());

    // Add second node in an overlay layer for props + layer filtering
    c.upsert_layer(LayerMeta {
        name: "energy".into(),
        label: Some("Energy Rules".into()),
        color: Some("#38bdf8".into()),
        description: None,
        readonly: false,
        source_ref: None,
        sort_order: 10,
    })
    .await
    .unwrap();

    let n2 = c
        .add_node(
            Node::new("concept", "Solar Energy Tax", "Solar energy credit and tax rule.")
                .layer("energy")
                .slug("rule-solar")
                .props(json!({ "tier": "staging", "port": 8080, "rate": 0.15 })),
        )
        .await
        .unwrap();

    // Structured NodeFilter + PropFilter parity
    let q_gt = c
        .query_nodes(
            &NodeFilter::new()
                .prop(PropFilter::Gt("port".into(), json!(6000)))
                .order_by(NodeOrder::PropDesc("port".into())),
        )
        .await
        .unwrap();
    assert_eq!(q_gt.len(), 1);
    assert_eq!(q_gt[0].id.as_deref(), Some(n2.as_str()));

    let q_in = c
        .query_nodes(
            &NodeFilter::new()
                .prop(PropFilter::In("tier".into(), vec![json!("primary"), json!("staging")]))
                .order_by(NodeOrder::PropAsc("port".into())),
        )
        .await
        .unwrap();
    assert_eq!(q_in.len(), 2);
    assert_eq!(q_in[0].id.as_deref(), Some(n1.as_str()));
    assert_eq!(q_in[1].id.as_deref(), Some(n2.as_str()));

    let q_exists = c
        .count_nodes(&NodeFilter::new().prop(PropFilter::Exists("rate".into())))
        .await
        .unwrap();
    assert_eq!(q_exists, 1);

    let q_missing_or = c
        .count_nodes(&NodeFilter::new().prop(PropFilter::MissingOrEq("archived".into(), json!(false))))
        .await
        .unwrap();
    assert_eq!(q_missing_or, 2);

    // ── 2. Hybrid RRF, Text-Only, and Semantic-Only Recall ───────────────────
    let text_hits = c
        .recall("pgvector database", RecallOpts::text_only(5))
        .await
        .unwrap();
    assert_eq!(text_hits.len(), 1);
    assert_eq!(text_hits[0].id, n1);

    let sem_hits = c
        .recall("solar energy", RecallOpts::semantic_only(5))
        .await
        .unwrap();
    assert!(!sem_hits.is_empty());
    assert_eq!(sem_hits[0].id, n2);

    let hyb_layer = c
        .recall("solar", RecallOpts::hybrid(5).layers(&["energy"]))
        .await
        .unwrap();
    assert_eq!(hyb_layer.len(), 1);
    assert_eq!(hyb_layer[0].id, n2);

    // ── 3. Soft-Delete, Partial Unique Slug Reuse & Conflict-Safe Restore ────
    let alpha_v1 = c
        .add_node(Node::new("concept", "Alpha v1", "Alpha original spec").slug("alpha-slug"))
        .await
        .unwrap();
    assert!(c.soft_delete_node(&alpha_v1).await.unwrap());
    assert!(!c.soft_delete_node(&alpha_v1).await.unwrap());
    assert!(c.get_node_by_slug("alpha-slug").await.unwrap().is_none());
    assert!(c
        .recall("Alpha original", RecallOpts::text_only(5))
        .await
        .unwrap()
        .is_empty());
    assert_eq!(
        c.count_nodes(&NodeFilter::new().only_deleted(true))
            .await
            .unwrap(),
        1
    );

    // Reusing slug while v1 is soft-deleted must succeed
    let alpha_v2 = c
        .add_node(Node::new("concept", "Alpha v2", "Alpha replacement").slug("alpha-slug"))
        .await
        .unwrap();
    assert_eq!(
        c.get_node_by_slug("alpha-slug").await.unwrap().unwrap().id.as_deref(),
        Some(alpha_v2.as_str())
    );

    // Restoring v1 clears conflicting slug cleanly with note
    let restored = c.restore_node(&alpha_v1).await.unwrap();
    assert!(restored.restored);
    assert_eq!(restored.cleared_conflicting_slug.as_deref(), Some("alpha-slug"));
    assert_eq!(restored.slug, None);
    assert!(restored.note.as_deref().unwrap_or("").contains("alpha-slug"));
    assert!(!c
        .recall("Alpha original", RecallOpts::text_only(5))
        .await
        .unwrap()
        .is_empty());

    // ── 4. Atomic apply_batch (rollback on error + multi-op commit) ──────────
    let rel_uses = c
        .relation("uses", "Subject depends on object component.")
        .await
        .unwrap();
    let count_before_fail = c.count_nodes(&NodeFilter::new()).await.unwrap();
    let failed_batch = c
        .apply_batch(vec![
            BatchOp::CreateNode {
                node: Node::new("concept", "Should Rollback", "Must not persist"),
                embedding: None,
            },
            BatchOp::UpdateNode {
                id: "nonexistent-node-id".into(),
                update: NodeUpdate::set_slug("boom"),
                embedding: None,
            },
        ])
        .await;
    assert!(failed_batch.is_err());
    assert_eq!(
        c.count_nodes(&NodeFilter::new()).await.unwrap(),
        count_before_fail
    );

    let svc_id = format!("rust-svc-{}", uuid::Uuid::now_v7());
    let edge_id = format!("edge-rust-pg-{}", uuid::Uuid::now_v7());
    let batch_rep = c
        .apply_batch(vec![
            BatchOp::CreateNode {
                node: Node::new("concept", "Rust Service", "Rust compiler backend service")
                    .id(&svc_id),
                embedding: None,
            },
            BatchOp::AddEdge {
                edge: Edge {
                    id: Some(edge_id.clone()),
                    status: EdgeStatus::Confirmed,
                    ..Edge::proposed(&svc_id, &rel_uses, &n1).valid_from("2025-06-01")
                },
            },
        ])
        .await
        .unwrap();
    assert_eq!(batch_rep.created_node_ids, vec![svc_id.clone()]);
    assert_eq!(batch_rep.added_edge_ids, vec![edge_id.clone()]);

    // ── 5. Bi-temporal expand + Multi-source corroboration ───────────────────
    let past = c
        .expand(
            ExpandOpts::from(&[svc_id.as_str()])
                .hops(1)
                .as_of("2025-01-15"),
        )
        .await
        .unwrap();
    assert!(past.edges.is_empty());

    let present = c
        .expand(
            ExpandOpts::from(&[svc_id.as_str()])
                .hops(1)
                .as_of("2025-07-01"),
        )
        .await
        .unwrap();
    assert_eq!(present.edges.len(), 1);
    assert_eq!(present.edges[0].id, edge_id);

    // Multi-source corroboration
    let s1 = c.add_source("doc://1", Some("text/plain"), "Source one text").await.unwrap();
    let s2 = c.add_source("doc://2", Some("text/plain"), "Source two text").await.unwrap();
    let prop_edge = c
        .add_edge(Edge::proposed(&n2, &rel_uses, &n1))
        .await
        .unwrap();
    assert!(c
        .store()
        .upsert_edge_evidence(
            c.namespace(),
            EdgeEvidenceInput {
                edge_id: prop_edge.clone(),
                source_id: s1.clone(),
                section: Some("sec1".into()),
                quote: Some("quote 1".into()),
                note: None,
            }
        )
        .await
        .unwrap());
    assert!(c
        .store()
        .upsert_edge_evidence(
            c.namespace(),
            EdgeEvidenceInput {
                edge_id: prop_edge.clone(),
                source_id: s2.clone(),
                section: Some("sec2".into()),
                quote: Some("quote 2".into()),
                note: None,
            }
        )
        .await
        .unwrap());
    c.store()
        .record_edge_evidence_judgement(c.namespace(), &prop_edge, &s1, 0.68, None)
        .await
        .unwrap();
    c.store()
        .record_edge_evidence_judgement(c.namespace(), &prop_edge, &s2, 0.68, None)
        .await
        .unwrap();
    let (_, promoted_status) = c
        .store()
        .recompute_edge_corroboration(c.namespace(), &prop_edge, 0.70, 0.20)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(promoted_status, EdgeStatus::Confirmed);

    // ── 6. AppStore (Documents, Threads, Audit & Undo/Redo) + Graph Purity ───
    let app = c.app().unwrap();
    app.put_document(
        AppDocumentInput::new("brief", "main")
            .title("Parity Brief")
            .body_text("XYZZY_APP_SECRET_BODY")
            .data_json(json!({ "approved": true })),
    )
    .await
    .unwrap();
    app.put_document(AppDocumentInput::new("settings", "ui").title("UI"))
        .await
        .unwrap();
    let kinds = app.list_document_kinds().await.unwrap();
    assert_eq!(kinds.len(), 2);
    assert_eq!(kinds[0].kind, "brief");
    assert_eq!(kinds[0].count, 1);
    assert_eq!(kinds[1].kind, "settings");
    assert_eq!(kinds[1].count, 1);

    let m1 = app
        .append_message("chat/1", "user", "XYZZY_APP_SECRET_MSG", json!({ "step": 1 }))
        .await
        .unwrap();
    let m2 = app
        .append_message("chat/1", "assistant", "Reply", json!({ "applied": [] }))
        .await
        .unwrap();
    assert_eq!(m1.seq, 1);
    assert_eq!(m2.seq, 2);
    let patched = app
        .patch_message_meta(&m2.id, json!({ "applied": [0] }))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(patched.meta_json["applied"], json!([0]));

    // Audited mutation + Undo + Redo
    let before = app
        .capture_graph_bundle(std::slice::from_ref(&n1), &[])
        .await
        .unwrap();
    c.update_node(&n1, NodeUpdate::merge_props(json!({ "tier": "canary" })))
        .await
        .unwrap();
    let after = app
        .capture_graph_bundle(std::slice::from_ref(&n1), &[])
        .await
        .unwrap();
    app.record_audit_event(NewAuditEvent {
        scope: "ops".into(),
        actor: "parity-test".into(),
        origin: "manual".into(),
        action: "node.edit".into(),
        summary: "Switched PG tier to canary".into(),
        target_ids: vec![n1.clone()],
        meta_json: json!({}),
        before,
        after,
        undoable: true,
        linked_event_id: None,
    })
    .await
    .unwrap();

    let sum = app.audit_summary().await.unwrap();
    assert!(sum.can_undo);
    assert!(!sum.can_redo);

    let undone = app.undo_last("parity-test").await.unwrap().unwrap();
    assert!(undone.summary.contains("canary"));
    assert_eq!(
        c.store().get_node(c.namespace(), &n1).await.unwrap().unwrap().props.unwrap()["tier"],
        "primary"
    );

    let redone = app.redo_last("parity-test").await.unwrap().unwrap();
    assert!(redone.summary.contains("canary"));
    assert_eq!(
        c.store().get_node(c.namespace(), &n1).await.unwrap().unwrap().props.unwrap()["tier"],
        "canary"
    );

    let md = app.export_audit_markdown(Some("ops")).await.unwrap();
    assert!(md.contains("Switched PG tier to canary"));
    assert_eq!(app.list_audit_events(&AuditFilter::new().scope("ops")).await.unwrap().len(), 3);

    // Graph purity: app_* content MUST NOT appear in recall
    assert!(c
        .recall("XYZZY_APP_SECRET_BODY XYZZY_APP_SECRET_MSG", RecallOpts::text_only(10))
        .await
        .unwrap()
        .is_empty());

    // ── 7. PPR, Symbolic SQL, Inverses, Contradictions, Supersede & Snapshots ─
    // Hyphenated props key
    c.update_node(&n2, NodeUpdate::merge_props(json!({ "tax-rate": 0.21 })))
        .await
        .unwrap();
    let hyph = c
        .count_nodes(&NodeFilter::new().prop(PropFilter::Gte("tax-rate".into(), json!(0.20))))
        .await
        .unwrap();
    assert_eq!(hyph, 1);

    // PPR ranking from svc_id should reach n1 (PostgreSQL)
    let ppr = c
        .store()
        .ppr_rank(
            c.namespace(),
            &epistia::PprOpts::from(&[svc_id.as_str()]),
            &epistia::Decay::default(),
        )
        .await
        .unwrap();
    assert!(ppr.hits.iter().any(|h| h.id == n1 && h.score > 0.0));

    // Symbolic SQL checks: shared_targets, relation_counts, nodes_missing_relation
    // Both svc_id and n2 now have confirmed `uses` edges pointing to n1!
    let shared = c
        .store()
        .shared_targets(c.namespace(), Some("uses"))
        .await
        .unwrap();
    assert!(shared.iter().any(|t| t.target_id == n1 && t.sources.len() == 2));

    let rel_counts = c
        .store()
        .relation_counts(c.namespace(), Some("uses"))
        .await
        .unwrap();
    assert!(rel_counts.iter().any(|rc| rc.relation == "uses" && rc.edge_count >= 2));

    let missing = c
        .store()
        .nodes_missing_relation(c.namespace(), Some("concept"), "uses", true)
        .await
        .unwrap();
    assert!(missing.iter().any(|m| m.id.as_deref() == Some(n1.as_str())));

    // Relation inverse + follow_inverses traversal
    let rel_used_by = c
        .relation("used_by", "Inverse of uses.")
        .await
        .unwrap();
    c.store()
        .add_inverse(&rel_uses, &rel_used_by, 0.95, None)
        .await
        .unwrap();
    let inv_exp = c
        .expand(ExpandOpts::from(&[n1.as_str()]).hops(1).follow_inverses(true))
        .await
        .unwrap();
    assert!(inv_exp.nodes.iter().any(|n| n.id == svc_id));

    // Contradiction lifecycle
    let contra_id = c
        .store()
        .add_contradiction(&edge_id, &prop_edge, 0.85, None)
        .await
        .unwrap();
    let open_c = c.store().open_contradictions(c.namespace()).await.unwrap();
    assert!(open_c.iter().any(|x| x.id == contra_id));
    c.store()
        .resolve_contradiction(
            c.namespace(),
            &contra_id,
            None,
            EdgeStatus::Rejected,
            Some("dismissed"),
        )
        .await
        .unwrap();
    assert!(c.store().open_contradictions(c.namespace()).await.unwrap().is_empty());

    // Supersede edge
    let new_edge_id = c
        .add_edge(Edge {
            status: EdgeStatus::Confirmed,
            ..Edge::proposed(&svc_id, &rel_uses, &n2)
        })
        .await
        .unwrap();
    c.store()
        .supersede_edge(c.namespace(), &edge_id, &new_edge_id, Some("migrated"))
        .await
        .unwrap();

    // Layer snapshot export + cross-layer import parity
    let mut snap = c
        .store()
        .export_layer_snapshot(c.namespace(), Some(&["energy".into()]))
        .await
        .unwrap();
    assert!(!snap.nodes.is_empty());
    // Re-importing existing IDs into a different layer in the same namespace must NOT hijack their owner layer
    let no_hijack = c
        .store()
        .apply_layer_snapshot(c.namespace(), "energy_copy", snap.clone(), true, Some("parity"))
        .await
        .unwrap();
    assert_eq!(no_hijack.nodes_upserted, 0);

    // Importing fresh node IDs into energy_copy upserts them cleanly
    for (n, _) in &mut snap.nodes {
        n.id = Some(uuid::Uuid::now_v7().to_string());
        n.slug = None;
    }
    snap.edges.clear();
    snap.mentions.clear();
    let import_rep = c
        .store()
        .apply_layer_snapshot(c.namespace(), "energy_copy", snap, true, Some("parity"))
        .await
        .unwrap();
    assert_eq!(import_rep.target_layer, "energy_copy");
    assert!(import_rep.nodes_upserted >= 1);

    // Usage telemetry + namespace stats
    c.store().record_usage(std::slice::from_ref(&n1), 0);
    c.store().flush_usage().await;
    let stats = c.store().namespace_stats(c.namespace()).await.unwrap();
    assert!(stats.content_nodes >= 4);
    assert!(stats.relation_nodes >= 2);

    // ── Schema v10 Parity: Tentative edges, edge.props, node_alias, bi-temporality, readonly guards ──
    let v10_a = c
        .add_node(
            Node::new("entity", "ParityV10A", "Initial body before edit")
                .valid_from("2024-01-01")
                .valid_until("2026-01-01"),
        )
        .await
        .unwrap();
    let v10_b = c
        .add_node(Node::new("entity", "ParityV10B", "Target entity"))
        .await
        .unwrap();
    let v10_peer = c
        .add_node(Node::new("entity", "ParityV10A Peer", "Secondary source mention"))
        .await
        .unwrap();

    // 1. Explicit Tentative edge + qualified edge.props + RFC 7396 merge + query_edges
    let v10_edge = c
        .add_edge(
            Edge::proposed(&v10_a, &rel_uses, &v10_b)
                .props(json!({ "dataset": "parity", "metric": "f1" })),
        )
        .await
        .unwrap();
    c.store()
        .set_edge_judgement(c.namespace(), &v10_edge, 0.61, "tentative")
        .await
        .unwrap();
    let qe_tent = c
        .query_edges(
            &epistia::EdgeFilter::new()
                .statuses(vec![EdgeStatus::Tentative])
                .prop(PropFilter::Eq("dataset".into(), json!("parity"))),
        )
        .await
        .unwrap();
    assert_eq!(qe_tent.len(), 1);
    assert_eq!(qe_tent[0].id, v10_edge);
    assert_eq!(
        qe_tent[0].props.as_ref().and_then(|p| p.get("metric")).and_then(|v| v.as_str()),
        Some("f1")
    );

    c.update_edge(
        &v10_edge,
        &epistia::EdgeUpdate {
            status: Some(EdgeStatus::Confirmed),
            judge_p: Some(Some(0.91)),
            props: Some(epistia::PropsPatch::Merge(json!({ "verified": true, "metric": null }))),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let qe_conf = c
        .query_edges(
            &epistia::EdgeFilter::new()
                .prop(PropFilter::Eq("verified".into(), json!(true))),
        )
        .await
        .unwrap();
    assert_eq!(qe_conf.len(), 1);
    assert!(
        qe_conf[0].props.as_ref().and_then(|p| p.get("metric")).is_none(),
        "RFC 7396 null must delete edge.props key"
    );
    let e_hist = c.edge_history(&v10_edge).await.unwrap();
    assert!(e_hist.len() >= 2, "edge_history must record judgement + update revisions");

    // 2. Bi-temporal node_version + get_node_at(as_of, known_at)
    c.update_node(
        &v10_a,
        NodeUpdate {
            body: Some("Revised body after edit".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let n_hist = c.node_history(&v10_a).await.unwrap();
    assert_eq!(n_hist.len(), 2, "node_history returns historical version + current head");
    assert_eq!(n_hist[0].body, "Initial body before edit");
    assert_eq!(n_hist[1].body, "Revised body after edit");
    let past_node = c
        .get_node_at(&v10_a, Some("2025-06-01"), Some(&n_hist[0].tx_from))
        .await
        .unwrap()
        .expect("node must exist at historical tx_from & valid as_of");
    assert_eq!(past_node.body, "Initial body before edit");
    let out_of_window = c
        .get_node_at(&v10_a, Some("2026-06-01"), None)
        .await
        .unwrap();
    assert!(out_of_window.is_none(), "expired node must be hidden outside valid_until");

    // 3. Reversible node_alias + soft_delete cleanup keeping peer visible
    c.alias_node(&v10_peer, &v10_b, None, Some(0.92), None)
        .await
        .unwrap();
    assert_eq!(c.list_node_aliases(Some(&v10_b)).await.unwrap().len(), 1);
    assert!(c.soft_delete_node(&v10_b).await.unwrap());
    assert!(
        c.list_node_aliases(Some(&v10_b)).await.unwrap().is_empty(),
        "soft_delete_node must remove incident node_alias rows on both SQLite and Postgres"
    );
    let peer_still_visible = c
        .query_nodes(&NodeFilter::new().kind("entity"))
        .await
        .unwrap();
    assert!(
        peer_still_visible.iter().any(|n| n.id.as_deref() == Some(v10_peer.as_str())),
        "peer node must remain visible after canonical is soft-deleted"
    );

    // 4. Readonly layer write refusal parity (SQLite + Postgres)
    c.upsert_layer(LayerMeta {
        description: Some("Readonly layer for parity test".into()),
        readonly: true,
        ..LayerMeta::new("ro_parity")
    })
    .await
    .unwrap();
    let ro_err = c
        .add_node(Node::new("entity", "Forbidden", "Should fail").layer("ro_parity"))
        .await;
    assert!(ro_err.is_err(), "inserting into readonly layer must fail on both backends");
}

#[tokio::test]
async fn sqlite_parity_full_suite() {
    let calls = Arc::new(AtomicUsize::new(0));
    let emb = CountingEmbedder {
        dim: 8,
        calls: calls.clone(),
    };
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("parity-sqlite")
        .embedder(emb)
        .build()
        .await
        .unwrap();
    run_full_parity_suite(&c, &calls).await;
}

#[cfg(feature = "postgres")]
#[tokio::test]
async fn postgres_parity_full_suite() {
    let Ok(dsn) = std::env::var("EPISTIA_TEST_POSTGRES_URL") else {
        eprintln!("skipping postgres_parity_full_suite (set EPISTIA_TEST_POSTGRES_URL to enable)");
        return;
    };
    let ns = format!("parity-pg-{}", uuid::Uuid::now_v7());
    let calls = Arc::new(AtomicUsize::new(0));
    let emb = CountingEmbedder {
        dim: 8,
        calls: calls.clone(),
    };
    let c = Epistia::builder()
        .postgres(&dsn)
        .namespace(&ns)
        .embedder(emb)
        .build()
        .await
        .unwrap();
    run_full_parity_suite(&c, &calls).await;
}
