//! Schema v9 & `epistia::app` integration test suite:
//! 1. Idempotent Schema v8 → v9 migration on an existing v8 DB with nodes + slugs
//! 2. `get_node_by_slug`, `SlugPatch::Clear`, soft-delete, slug reuse, & `restore_node` slug conflict
//! 3. Atomic `apply_batch` execution and full transaction rollback on mid-batch errors
//! 4. `DocumentStore` CRUD, pagination, and namespace isolation
//! 5. `ThreadStore` monotonic `seq`, `patch_message_meta` (RFC 7396), list, and `clear_thread`
//! 6. `AuditStore` + `UndoRedoEngine` end-to-end atomic undo/redo/re-undo/invalidation + Markdown export
//! 7. Zero graph pollution from `app_*` tables and zero soft-deleted leaks across all active graph APIs

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use epistia::app::{AppDocumentInput, AuditFilter, NewAuditEvent};
use epistia::{
    BatchOp, Epistia, Edge, EdgeStatus, Embedder, Node, NodeFilter, NodeUpdate, PropsPatch,
    RecallOpts, Result, SlugPatch, SqliteStore,
};
use serde_json::json;

struct DeterministicEmbedder {
    calls: Arc<AtomicUsize>,
}

impl DeterministicEmbedder {
    fn new() -> (Self, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        (Self { calls: Arc::clone(&calls) }, calls)
    }
}

#[async_trait]
impl Embedder for DeterministicEmbedder {
    fn model(&self) -> &str {
        "schema-v9-test-embed"
    }
    fn dim(&self) -> usize {
        4
    }
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(texts
            .iter()
            .map(|t| {
                let low = t.to_lowercase();
                if low.contains("alpha") || low.contains("heffing") {
                    vec![1.0, 0.0, 0.0, 0.0]
                } else if low.contains("beta") || low.contains("vrijstelling") {
                    vec![0.0, 1.0, 0.0, 0.0]
                } else {
                    vec![0.0, 0.0, 1.0, 0.0]
                }
            })
            .collect())
    }
}

#[tokio::test]
async fn schema_v8_to_v9_migration_preserves_nodes_slugs_and_creates_app_tables() {
    let dir = std::env::temp_dir().join(format!("epistia-v8-v9-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("legacy-v8.db");

    // Seed a database and downgrade it to an exact Schema v8 layout
    let existing_id = {
        let store = SqliteStore::open(&path).unwrap();
        let id = store
            .add_node(
                "workspace",
                Node::new("article", "Artikel 1", "Letterlijke wettekst.")
                    .slug("art-1")
                    .props(json!({ "bwb_id": "BWBR0005537" })),
            )
            .unwrap();
        let conn = store.conn();
        conn.execute_batch(
            "DROP VIEW IF EXISTS edge_traversable;
             DROP VIEW IF EXISTS edge_resolved;
             DROP TRIGGER IF EXISTS node_alias_check_ins;
             DROP TRIGGER IF EXISTS node_alias_check_upd;
             DROP TABLE IF EXISTS node_alias;
             DROP TABLE IF EXISTS node_version;
             DROP TABLE IF EXISTS edge_history;
             DROP TABLE IF EXISTS app_messages;
             DROP TABLE IF EXISTS app_threads;
             DROP TABLE IF EXISTS app_documents;
             DROP TABLE IF EXISTS app_audit_events;
             DROP TRIGGER IF EXISTS node_fts_ins;
             DROP TRIGGER IF EXISTS node_fts_del;
             DROP TRIGGER IF EXISTS node_fts_upd_active;
             DROP TRIGGER IF EXISTS node_fts_upd_soft_del;
             DROP TRIGGER IF EXISTS node_fts_upd_restore;
             DROP INDEX IF EXISTS node_ns_deleted;
             DROP INDEX IF EXISTS node_ns_slug;
             ALTER TABLE node DROP COLUMN deleted_at;
             CREATE UNIQUE INDEX node_ns_slug ON node(namespace, slug);
             CREATE TRIGGER node_fts_ins AFTER INSERT ON node BEGIN
               INSERT INTO node_fts(rowid, label, body) VALUES (new.rowid, new.label, new.body);
             END;
             CREATE TRIGGER node_fts_del AFTER DELETE ON node BEGIN
               INSERT INTO node_fts(node_fts, rowid, label, body) VALUES ('delete', old.rowid, old.label, old.body);
             END;
             CREATE TRIGGER node_fts_upd AFTER UPDATE OF label, body ON node BEGIN
               INSERT INTO node_fts(node_fts, rowid, label, body) VALUES ('delete', old.rowid, old.label, old.body);
               INSERT INTO node_fts(rowid, label, body) VALUES (new.rowid, new.label, new.body);
             END;
             UPDATE meta SET value = '8' WHERE key = 'schema_version';",
        )
        .unwrap();
        id
    };

    // Reopen through Epistia — must transparently migrate v8 -> v9
    let c = Epistia::builder()
        .sqlite(&path)
        .namespace("workspace")
        .build()
        .await
        .unwrap();

    let by_slug = c.get_node_by_slug("art-1").await.unwrap().unwrap();
    assert_eq!(by_slug.id.as_deref(), Some(existing_id.as_str()));
    assert_eq!(by_slug.label, "Artikel 1");
    assert_eq!(by_slug.props, Some(json!({ "bwb_id": "BWBR0005537" })));
    assert_eq!(by_slug.deleted_at, None);

    // Partial slug index works after migration: soft-delete + recreate with identical slug succeeds
    assert!(c.soft_delete_node(&existing_id).await.unwrap());
    let replacement_id = c
        .add_node(Node::new("article", "Artikel 1 (nieuw)", "Nieuwe tekst.").slug("art-1"))
        .await
        .unwrap();
    assert_ne!(replacement_id, existing_id);
    assert_eq!(
        c.get_node_by_slug("art-1").await.unwrap().unwrap().id.as_deref(),
        Some(replacement_id.as_str())
    );

    // App tables are ready immediately after migration
    let app = c.app().unwrap();
    app.put_document(
        AppDocumentInput::new("brief", "main")
            .title("Dossier Brief")
            .data_json(json!({ "confirmed": true })),
    )
    .await
    .unwrap();
    let doc = app.get_document("brief", "main").await.unwrap().unwrap();
    assert_eq!(doc.title, "Dossier Brief");

    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn slug_lookup_clear_slug_soft_delete_recreate_and_restore_conflict() {
    let (emb, embed_calls) = DeterministicEmbedder::new();
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("demo")
        .embedder(emb)
        .build()
        .await
        .unwrap();

    let id1 = c
        .add_node(
            Node::new("domain_concept", "Alpha Heffing", "Alpha definieert de heffingsgrondslag.")
                .slug("concept-alpha"),
        )
        .await
        .unwrap();
    assert_eq!(embed_calls.load(Ordering::SeqCst), 1);

    // 1. Direct slug lookup works
    let found = c.get_node_by_slug("concept-alpha").await.unwrap().unwrap();
    assert_eq!(found.id.as_deref(), Some(id1.as_str()));

    // 2. NodeUpdate::clear_slug() explicitly clears slug to NULL with 0 embedder calls
    c.update_node(&id1, NodeUpdate::clear_slug()).await.unwrap();
    assert_eq!(embed_calls.load(Ordering::SeqCst), 1);
    assert!(c.get_node_by_slug("concept-alpha").await.unwrap().is_none());
    assert_eq!(c.store().get_node("demo", &id1).await.unwrap().unwrap().slug, None);

    // 3. Re-assign slug with NodeUpdate::set_slug() (still 0 embedder calls)
    c.update_node(&id1, NodeUpdate::set_slug("concept-alpha"))
        .await
        .unwrap();
    assert_eq!(embed_calls.load(Ordering::SeqCst), 1);
    assert!(c.get_node_by_slug("concept-alpha").await.unwrap().is_some());

    // 4. Soft-delete removes node from slug lookup, FTS5, semantic recall, and default NodeFilter
    assert!(c.soft_delete_node(&id1).await.unwrap());
    // Soft-deleting again is an idempotent false
    assert!(!c.soft_delete_node(&id1).await.unwrap());
    assert!(c.get_node_by_slug("concept-alpha").await.unwrap().is_none());
    assert!(c
        .recall("heffingsgrondslag", RecallOpts::text_only(10))
        .await
        .unwrap()
        .is_empty());
    assert!(c
        .recall("alpha", RecallOpts::semantic_only(10))
        .await
        .unwrap()
        .is_empty());
    assert!(c
        .recall("alpha heffingsgrondslag", RecallOpts::hybrid(10))
        .await
        .unwrap()
        .is_empty());
    assert_eq!(c.count_nodes(&NodeFilter::new()).await.unwrap(), 0);
    assert_eq!(
        c.count_nodes(&NodeFilter::new().include_deleted(true))
            .await
            .unwrap(),
        1
    );
    assert_eq!(
        c.count_nodes(&NodeFilter::new().only_deleted(true))
            .await
            .unwrap(),
        1
    );
    let deleted_row = c
        .query_nodes(&NodeFilter::new().only_deleted(true))
        .await
        .unwrap();
    assert_eq!(deleted_row.len(), 1);
    assert!(deleted_row[0].deleted_at.is_some());
    assert_eq!(deleted_row[0].slug.as_deref(), Some("concept-alpha"));

    // 5. Recreate a new active node with the exact same slug -> succeeds via partial unique index!
    let id2 = c
        .add_node(
            Node::new("domain_concept", "Alpha Heffing v2", "Beta nieuwe omschrijving.")
                .slug("concept-alpha"),
        )
        .await
        .unwrap();
    assert_eq!(
        c.get_node_by_slug("concept-alpha").await.unwrap().unwrap().id.as_deref(),
        Some(id2.as_str())
    );

    // 6. Restore old node -> handles slug conflict cleanly (clears slug, returns clear note, re-indexes FTS & vec)
    let outcome = c.restore_node(&id1).await.unwrap();
    assert!(outcome.restored);
    assert!(!outcome.already_active);
    assert_eq!(
        outcome.cleared_conflicting_slug.as_deref(),
        Some("concept-alpha")
    );
    assert_eq!(outcome.slug, None);
    assert!(outcome
        .note
        .as_deref()
        .unwrap_or("")
        .contains("concept-alpha"));

    // Active slug still points to id2, while id1 is active again and searchable via FTS + semantic recall!
    assert_eq!(
        c.get_node_by_slug("concept-alpha").await.unwrap().unwrap().id.as_deref(),
        Some(id2.as_str())
    );
    let restored_fts = c
        .recall("heffingsgrondslag", RecallOpts::text_only(10))
        .await
        .unwrap();
    assert_eq!(restored_fts.len(), 1);
    assert_eq!(restored_fts[0].id, id1);

    let restored_vec = c
        .recall("alpha", RecallOpts::semantic_only(10))
        .await
        .unwrap();
    assert!(restored_vec.iter().any(|h| h.id == id1));

    // Restoring an already-active node is an idempotent no-op
    let again = c.restore_node(&id1).await.unwrap();
    assert!(!again.restored);
    assert!(again.already_active);

    // 7. Hard-deleting a soft-deleted node must NOT corrupt external-content FTS5!
    assert!(c.soft_delete_node(&id1).await.unwrap());
    c.delete_node(&id1).await.unwrap();
    // FTS5 remains healthy for remaining nodes
    let remaining = c
        .recall("nieuwe omschrijving", RecallOpts::text_only(10))
        .await
        .unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].id, id2);
}

#[tokio::test]
async fn apply_batch_is_atomic_and_rolls_back_on_error() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("demo")
        .build()
        .await
        .unwrap();

    let rel_id = c.relation("refers_to", "Refers to").await.unwrap();
    let existing_id = c
        .add_node(Node::new("article", "Art 1", "Body 1").slug("art-1"))
        .await
        .unwrap();

    // Case 1: Error in op 2 (missing node UUID) rolls back op 1 (CreateNode) completely!
    let err = c
        .apply_batch(vec![
            BatchOp::CreateNode {
                node: Node::new("article", "Art 2", "Should rollback").slug("art-2"),
                embedding: None,
            },
            BatchOp::UpdateNode {
                id: "00000000-0000-0000-0000-000000000000".into(),
                update: NodeUpdate::set_slug("never"),
                embedding: None,
            },
        ])
        .await;
    assert!(err.is_err());
    assert!(
        c.get_node_by_slug("art-2").await.unwrap().is_none(),
        "step 1 CreateNode must be rolled back when step 2 fails"
    );
    assert_eq!(c.count_nodes(&NodeFilter::new()).await.unwrap(), 1);

    // Case 2: Duplicate active slug in op 2 rolls back op 1 UpdateNode completely!
    let err_slug = c
        .apply_batch(vec![
            BatchOp::UpdateNode {
                id: existing_id.clone(),
                update: NodeUpdate {
                    label: Some("Art 1 Mutated".into()),
                    ..Default::default()
                },
                embedding: None,
            },
            BatchOp::CreateNode {
                node: Node::new("article", "Conflict", "Duplicate slug").slug("art-1"),
                embedding: None,
            },
        ])
        .await;
    assert!(err_slug.is_err());
    assert_eq!(
        c.store().get_node("demo", &existing_id).await.unwrap().unwrap().label,
        "Art 1",
        "step 1 UpdateNode must be rolled back on step 2 UNIQUE constraint error"
    );

    // Case 3: Invalid edge (rel_id pointing to non-relation node) rolls back step 1 CreateNode!
    let err_fk = c
        .apply_batch(vec![
            BatchOp::CreateNode {
                node: Node::new("article", "Art 3", "Should rollback").slug("art-3"),
                embedding: None,
            },
            BatchOp::AddEdge {
                edge: Edge::proposed(&existing_id, &existing_id, &existing_id),
            },
        ])
        .await;
    assert!(err_fk.is_err());
    assert!(c.get_node_by_slug("art-3").await.unwrap().is_none());

    // Case 4: Valid multi-op batch commits everything together cleanly
    let new_node_id = uuid::Uuid::now_v7().to_string();
    let new_edge_id = uuid::Uuid::now_v7().to_string();
    let report = c
        .apply_batch(vec![
            BatchOp::CreateNode {
                node: Node::new("article", "Art 2", "Committed body")
                    .id(&new_node_id)
                    .slug("art-2"),
                embedding: None,
            },
            BatchOp::AddEdge {
                edge: Edge {
                    id: Some(new_edge_id.clone()),
                    status: EdgeStatus::Proposed,
                    ..Edge::proposed(&existing_id, &rel_id, &new_node_id)
                },
            },
            BatchOp::SetEdgeStatus {
                edge_id: new_edge_id.clone(),
                status: EdgeStatus::Confirmed,
                reason: Some("batch confirmed".into()),
            },
        ])
        .await
        .unwrap();
    assert_eq!(report.created_node_ids, vec![new_node_id.clone()]);
    assert_eq!(report.added_edge_ids, vec![new_edge_id.clone()]);
    assert_eq!(report.updated_edge_ids, vec![new_edge_id.clone()]);
    assert_eq!(
        c.store().get_edge("demo", &new_edge_id).await.unwrap().unwrap().status,
        "confirmed"
    );
}

#[tokio::test]
async fn document_store_and_thread_store_crud_and_isolation() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("dossier-a")
        .build()
        .await
        .unwrap();
    let app = c.app().unwrap();

    // --- DocumentStore CRUD + upsert + pagination + namespace isolation ---
    let d1 = app
        .put_document(
            AppDocumentInput::new("brief", "current")
                .title("Opdracht v1")
                .body_text("Analyseer Wbm.")
                .data_json(json!({ "confirmed": false, "peildatum": "2026-01-01" })),
        )
        .await
        .unwrap();
    assert_eq!(d1.namespace, "dossier-a");
    assert_eq!(d1.title, "Opdracht v1");

    // Upsert updates in place
    app.put_document(
        AppDocumentInput::new("brief", "current")
            .title("Opdracht v2")
            .body_text("Analyseer Wbm hoofdstuk 2.")
            .data_json(json!({ "confirmed": true, "peildatum": "2026-01-01" })),
    )
    .await
    .unwrap();
    let got = app.get_document("brief", "current").await.unwrap().unwrap();
    assert_eq!(got.title, "Opdracht v2");
    assert_eq!(got.data_json["confirmed"], true);

    app.put_document(AppDocumentInput::new("brief", "archive-1").title("Old"))
        .await
        .unwrap();
    app.put_document(AppDocumentInput::new("settings", "ui").title("UI Settings"))
        .await
        .unwrap();
    let kinds = app.list_document_kinds().await.unwrap();
    assert_eq!(kinds.len(), 2);
    assert_eq!(kinds[0].kind, "brief");
    assert_eq!(kinds[0].count, 2);
    assert_eq!(kinds[1].kind, "settings");
    assert_eq!(kinds[1].count, 1);

    let page1 = app.list_documents("brief", 1, 0).await.unwrap();
    let page2 = app.list_documents("brief", 1, 1).await.unwrap();
    assert_eq!(page1.len(), 1);
    assert_eq!(page2.len(), 1);
    assert_ne!(page1[0].doc_key, page2[0].doc_key);

    // Other namespace is strictly isolated
    let other_ns = c.with_namespace("dossier-b");
    assert!(other_ns
        .app()
        .unwrap()
        .get_document("brief", "current")
        .await
        .unwrap()
        .is_none());
    assert!(other_ns.app().unwrap().list_document_kinds().await.unwrap().is_empty());

    assert!(app.delete_document("brief", "archive-1").await.unwrap());
    assert!(!app.delete_document("brief", "archive-1").await.unwrap());

    // --- ThreadStore append + monotonic seq + patch_message_meta + list + clear ---
    let m1 = app
        .append_message(
            "wetsanalyse",
            "user",
            "Wat is de heffingsgrondslag?",
            json!({ "focus_label": "Art 2.14" }),
        )
        .await
        .unwrap();
    assert_eq!(m1.seq, 1);

    let m2 = app
        .append_message(
            "wetsanalyse",
            "assistant",
            "De heffingsgrondslag is de geleverde hoeveelheid.",
            json!({
                "proposed_actions": ["add_concept", "flag_norm"],
                "applied_action_indices": [],
                "temp_flag": true
            }),
        )
        .await
        .unwrap();
    assert_eq!(m2.seq, 2);

    // RFC 7396 merge patch updates meta_json atomically without rewriting thread
    let patched = app
        .patch_message_meta(
            &m2.id,
            json!({ "applied_action_indices": [0], "temp_flag": null }),
        )
        .await
        .unwrap()
        .unwrap();
    assert_eq!(patched.meta_json["applied_action_indices"], json!([0]));
    assert_eq!(
        patched.meta_json["proposed_actions"],
        json!(["add_concept", "flag_norm"])
    );
    assert!(patched.meta_json.get("temp_flag").is_none());

    // Cross-namespace patch must be rejected cleanly (None)
    assert!(other_ns
        .app()
        .unwrap()
        .patch_message_meta(&m2.id, json!({ "hacked": true }))
        .await
        .unwrap()
        .is_none());

    let msgs = app.list_messages("wetsanalyse", 50, 0).await.unwrap();
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[0].seq, 1);
    assert_eq!(msgs[1].seq, 2);

    let threads = app.list_threads().await.unwrap();
    assert_eq!(threads.len(), 1);
    assert_eq!(threads[0].thread_key, "wetsanalyse");
    assert_eq!(threads[0].message_count, 2);

    let cleared = app.clear_thread("wetsanalyse").await.unwrap();
    assert_eq!(cleared, 2);
    assert!(app.list_messages("wetsanalyse", 50, 0).await.unwrap().is_empty());

    // Next append restarts cleanly at seq = 1
    let m_after = app
        .append_message("wetsanalyse", "user", "Opnieuw beginnen", json!({}))
        .await
        .unwrap();
    assert_eq!(m_after.seq, 1);
}

#[tokio::test]
async fn audit_store_and_atomic_undo_redo_engine_end_to_end() {
    let (emb, _) = DeterministicEmbedder::new();
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("workspace")
        .embedder(emb)
        .build()
        .await
        .unwrap();
    let app = c.app().unwrap();

    let rel_id = c.relation("defines", "Defines concept").await.unwrap();
    let art_id = c
        .add_node(
            Node::new("article", "Artikel 1", "Alpha oorspronkelijke tekst")
                .slug("art-1")
                .props(json!({ "status": "proposed" })),
        )
        .await
        .unwrap();
    let concept_id = c
        .add_node(
            Node::new("domain_concept", "Heffing", "Beta oorspronkelijke definitie")
                .slug("concept-heffing")
                .props(json!({ "review_status": "proposed" })),
        )
        .await
        .unwrap();
    let edge_id = c
        .add_edge(Edge {
            status: EdgeStatus::Confirmed,
            ..Edge::proposed(&art_id, &rel_id, &concept_id)
        })
        .await
        .unwrap();

    // --- Audited Mutation 1: Edit concept + soft-delete art + reject edge + create new node ---
    let before1 = app
        .capture_graph_bundle(&[art_id.clone(), concept_id.clone()], &[])
        .await
        .unwrap();
    let created_id = uuid::Uuid::now_v7().to_string();
    c.apply_batch(vec![
        BatchOp::UpdateNode {
            id: concept_id.clone(),
            update: NodeUpdate {
                label: Some("Heffing (bevestigd)".into()),
                body: Some("Beta gewijzigde definitie".into()),
                slug: SlugPatch::Set("concept-heffing-v2".into()),
                props: Some(PropsPatch::Merge(json!({ "review_status": "confirmed" }))),
                ..Default::default()
            },
            embedding: None,
        },
        BatchOp::SoftDeleteNode { id: art_id.clone() },
        BatchOp::SetEdgeStatus {
            edge_id: edge_id.clone(),
            status: EdgeStatus::Rejected,
            reason: Some("removed during cleanup".into()),
        },
        BatchOp::CreateNode {
            node: Node::new("open_norm", "Redelijke termijn", "Nieuwe open norm")
                .id(&created_id)
                .slug("norm-1"),
            embedding: None,
        },
    ])
    .await
    .unwrap();

    let after1 = app
        .capture_graph_bundle(
            &[art_id.clone(), concept_id.clone(), created_id.clone()],
            std::slice::from_ref(&edge_id),
        )
        .await
        .unwrap();
    let ev1 = app
        .record_audit_event(NewAuditEvent {
            scope: "wetsanalyse".into(),
            actor: "alice".into(),
            origin: "manual".into(),
            action: "concept.batch_cleanup".into(),
            summary: "Concept bevestigd, artikel verwijderd en norm toegevoegd".into(),
            target_ids: vec![concept_id.clone(), art_id.clone(), created_id.clone()],
            meta_json: json!({ "step": 3 }),
            before: before1,
            after: after1,
            undoable: true,
            linked_event_id: None,
        })
        .await
        .unwrap();

    let sum1 = app.audit_summary().await.unwrap();
    assert_eq!(sum1.total_events, 1);
    assert!(sum1.can_undo);
    assert!(!sum1.can_redo);
    assert_eq!(sum1.undo_scope.as_deref(), Some("wetsanalyse"));

    // --- UNDO 1 ---
    let undone = app.undo_last("alice").await.unwrap().unwrap();
    assert_eq!(undone.target_event_id, ev1.id);

    // Verify exact graph state restored atomically!
    let art_restored = c.get_node_by_slug("art-1").await.unwrap().unwrap();
    assert_eq!(art_restored.id.as_deref(), Some(art_id.as_str()));
    assert_eq!(art_restored.deleted_at, None);
    let concept_restored = c
        .get_node_by_slug("concept-heffing")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(concept_restored.label, "Heffing");
    assert_eq!(
        concept_restored.props,
        Some(json!({ "review_status": "proposed" }))
    );
    // Newly created node was soft-deleted by undo
    assert!(c.get_node_by_slug("norm-1").await.unwrap().is_none());
    assert!(c
        .store()
        .get_node("workspace", &created_id)
        .await
        .unwrap()
        .unwrap()
        .deleted_at
        .is_some());
    // Edge status restored back to confirmed
    assert_eq!(
        c.store().get_edge("workspace", &edge_id).await.unwrap().unwrap().status,
        "confirmed"
    );

    let sum_after_undo = app.audit_summary().await.unwrap();
    assert!(!sum_after_undo.can_undo);
    assert!(sum_after_undo.can_redo);
    assert_eq!(sum_after_undo.total_events, 2); // original + undo trail

    // --- REDO 1 ---
    let redone = app.redo_last("alice").await.unwrap().unwrap();
    assert_eq!(redone.target_event_id, ev1.id);
    assert!(c.get_node_by_slug("art-1").await.unwrap().is_none());
    assert_eq!(
        c.get_node_by_slug("concept-heffing-v2")
            .await
            .unwrap()
            .unwrap()
            .label,
        "Heffing (bevestigd)"
    );
    assert!(c.get_node_by_slug("norm-1").await.unwrap().is_some());
    assert_eq!(
        c.store().get_edge("workspace", &edge_id).await.unwrap().unwrap().status,
        "rejected"
    );

    // After redo, event is undoable AGAIN!
    let sum_after_redo = app.audit_summary().await.unwrap();
    assert!(sum_after_redo.can_undo);
    assert!(!sum_after_redo.can_redo);

    // Undo a second time, then record a new forward mutation -> redo stack must be invalidated!
    assert!(app.undo_last("alice").await.unwrap().is_some());
    assert!(app.audit_summary().await.unwrap().can_redo);

    app.record_audit_event(NewAuditEvent {
        scope: "data_model".into(),
        actor: "ai".into(),
        origin: "ai".into(),
        action: "dm.edit".into(),
        summary: "Nieuwe mutatie invalideert redo".into(),
        target_ids: vec![concept_id.clone()],
        meta_json: json!({}),
        before: Default::default(),
        after: Default::default(),
        undoable: true,
        linked_event_id: None,
    })
    .await
    .unwrap();
    let sum_invalidated = app.audit_summary().await.unwrap();
    assert!(sum_invalidated.can_undo);
    assert!(!sum_invalidated.can_redo);
    assert!(app.redo_last("alice").await.unwrap().is_none());

    // Filtering + Markdown export
    let ai_events = app
        .list_audit_events(&AuditFilter::new().scope("data_model").origin("ai"))
        .await
        .unwrap();
    assert_eq!(ai_events.len(), 1);
    assert_eq!(ai_events[0].action, "dm.edit");

    let md = app.export_audit_markdown(None).await.unwrap();
    assert!(md.contains("# Audit Log — `workspace`"));
    assert!(md.contains("concept.batch_cleanup"));
    assert!(md.contains("undone (invalidated)"));
}

#[tokio::test]
async fn zero_graph_pollution_from_app_tables_and_soft_deleted_nodes() {
    let (emb, _) = DeterministicEmbedder::new();
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("clean")
        .embedder(emb)
        .build()
        .await
        .unwrap();
    let app = c.app().unwrap();

    // Populate all app tables with unique sentinel tokens
    app.put_document(
        AppDocumentInput::new("brief", "b1")
            .title("XYZZY_APP_DOC_777")
            .body_text("XYZZY_APP_DOC_777 body content")
            .data_json(json!({ "secret": "XYZZY_APP_DOC_777" })),
    )
    .await
    .unwrap();
    app.append_message(
        "chat-1",
        "user",
        "XYZZY_APP_MSG_777 message text",
        json!({ "tag": "XYZZY_APP_MSG_777" }),
    )
    .await
    .unwrap();
    app.record_audit_event(NewAuditEvent {
        scope: "step1".into(),
        actor: "user".into(),
        origin: "manual".into(),
        action: "XYZZY_APP_AUDIT_777".into(),
        summary: "XYZZY_APP_AUDIT_777 audit summary".into(),
        target_ids: vec![],
        meta_json: json!({}),
        before: Default::default(),
        after: Default::default(),
        undoable: false,
        linked_event_id: None,
    })
    .await
    .unwrap();

    // Add 2 real graph nodes + 1 confirmed edge, then soft-delete one of them
    let rel_id = c.relation("links_to", "Links").await.unwrap();
    let active_id = c
        .add_node(Node::new("concept", "Active Alpha", "Active node alpha"))
        .await
        .unwrap();
    let deleted_id = c
        .add_node(Node::new(
            "concept",
            "Deleted Alpha XYZZY_SOFT_DEL_888",
            "Soft deleted alpha XYZZY_SOFT_DEL_888",
        ))
        .await
        .unwrap();
    c.add_edge(Edge {
        status: EdgeStatus::Confirmed,
        ..Edge::proposed(&active_id, &rel_id, &deleted_id)
    })
    .await
    .unwrap();
    assert!(c.soft_delete_node(&deleted_id).await.unwrap());

    // 1. Recall (text, semantic, hybrid) sees ZERO app records and ZERO soft-deleted nodes
    for q in [
        "XYZZY_APP_DOC_777",
        "XYZZY_APP_MSG_777",
        "XYZZY_APP_AUDIT_777",
        "XYZZY_SOFT_DEL_888",
    ] {
        assert!(
            c.recall(q, RecallOpts::text_only(20)).await.unwrap().is_empty(),
            "text recall leaked {q}"
        );
    }
    let sem_hits = c
        .recall("alpha", RecallOpts::semantic_only(20))
        .await
        .unwrap();
    assert_eq!(sem_hits.len(), 1);
    assert_eq!(sem_hits[0].id, active_id);

    let hyb_hits = c.recall("alpha", RecallOpts::hybrid(20)).await.unwrap();
    assert_eq!(hyb_hits.len(), 1);
    assert_eq!(hyb_hits[0].id, active_id);

    // 2. query_nodes, count_nodes, list_nodes_by_kind, list_nodes_in_layer, content_nodes_summary,
    //    community_graph_edges, and namespace_stats all see ONLY the 1 active content node!
    assert_eq!(c.count_nodes(&NodeFilter::new()).await.unwrap(), 1);
    let qn = c.query_nodes(&NodeFilter::new()).await.unwrap();
    assert_eq!(qn.len(), 1);
    assert_eq!(qn[0].id.as_deref(), Some(active_id.as_str()));

    assert_eq!(
        c.store()
            .list_nodes_by_kind("clean", None, 100)
            .await
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        c.store()
            .list_nodes_in_layer("clean", "base", None, 100)
            .await
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        c.store()
            .content_nodes_summary("clean")
            .await
            .unwrap()
            .len(),
        1
    );
    assert!(c
        .store()
        .community_graph_edges("clean", None, true)
        .await
        .unwrap()
        .is_empty());

    let stats = c.store().namespace_stats("clean").await.unwrap();
    assert_eq!(stats.content_nodes, 1);
    assert_eq!(stats.confirmed_edges, 0);
}

#[tokio::test]
async fn undo_handles_external_slug_conflict_without_unique_error() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("workspace")
        .build()
        .await
        .unwrap();
    let app = c.app().unwrap();

    // 1. Seed original node with slug "art-shared"
    let orig_id = c
        .add_node(Node::new("article", "Original Art", "Original body").slug("art-shared"))
        .await
        .unwrap();

    // 2. Soft-delete original node inside an audited event
    let before = app
        .capture_graph_bundle(std::slice::from_ref(&orig_id), &[])
        .await
        .unwrap();
    assert!(c.soft_delete_node(&orig_id).await.unwrap());
    let after = app
        .capture_graph_bundle(std::slice::from_ref(&orig_id), &[])
        .await
        .unwrap();
    app.record_audit_event(NewAuditEvent {
        scope: "wetsanalyse".into(),
        actor: "alice".into(),
        origin: "manual".into(),
        action: "article.delete".into(),
        summary: "Soft-delete Original Art".into(),
        target_ids: vec![orig_id.clone()],
        meta_json: json!({}),
        before,
        after,
        undoable: true,
        linked_event_id: None,
    })
    .await
    .unwrap();

    // 3. Outside the audit log, another active node claims the exact same slug "art-shared"
    let external_id = c
        .add_node(Node::new("article", "External Art", "Claimed slug").slug("art-shared"))
        .await
        .unwrap();

    // 4. Undo must succeed cleanly (no UNIQUE constraint failure), restore orig_id with slug=None,
    //    keep external_id owning "art-shared", and emit a conflict note in batch_report.notes!
    let undone = app.undo_last("alice").await.unwrap().unwrap();
    assert!(
        undone
            .batch_report
            .notes
            .iter()
            .any(|n| n.contains("art-shared")),
        "expected slug conflict note, got {:?}",
        undone.batch_report.notes
    );
    let restored = c.store().get_node("workspace", &orig_id).await.unwrap().unwrap();
    assert_eq!(restored.deleted_at, None);
    assert_eq!(restored.label, "Original Art");
    assert_eq!(restored.slug, None);

    let holder = c.get_node_by_slug("art-shared").await.unwrap().unwrap();
    assert_eq!(holder.id.as_deref(), Some(external_id.as_str()));
}
