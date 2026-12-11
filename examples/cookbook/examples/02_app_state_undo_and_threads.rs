//! Example 02 — Knowledge Graph + Isolated `epistia::app` (Documents, Threads, Trash & Undo/Redo)
//!
//! Run from the repository root:
//! ```bash
//! cargo run --example 02_app_state_undo_and_threads
//! ```
//!
//! What this demonstrates (100% offline, identical API on SQLite and PostgreSQL):
//! 1. Storing application documents (`app_documents`) in the SAME database file without
//!    polluting the knowledge graph, FTS5 search, or vector embeddings.
//! 2. Persisting multi-turn AI assistant chat histories (`app_threads` / `app_messages`)
//!    keyed by domain workflow step.
//! 3. Executing multi-node mutations with `AuditStore` + `UndoRedoEngine`:
//!    soft-deleting a node + editing another node, rolling back atomically with
//!    `app.undo_last("alice")`, re-applying with `app.redo_last("alice")`, and
//!    exporting a clean Markdown audit trail.

use epistia::app::{AppDocumentInput, AuditFilter, NewAuditEvent};
use epistia::{Epistia, Node, NodeUpdate, RecallOpts};
use serde_json::json;

#[tokio::main]
async fn main() -> epistia::Result<()> {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("workbench")
        .build()
        .await?;
    let app = c.app().expect("SQLite and PostgreSQL both wire AppStore");

    // 1. Store arbitrary app documents (briefs, scratchpads, UI state) outside the graph.
    let brief = app
        .put_document(
            AppDocumentInput::new("brief", "current")
                .title("Q4 Platform Migration Brief")
                .body_text("Keep downtime under 60 seconds. SECRET_APP_TOKEN_991 should stay out of graph search.")
                .data_json(json!({ "target_quarter": "2026-Q4", "priority": "P0" })),
        )
        .await?;
    println!("[1] Saved isolated app document: {}/{} ({})", brief.kind, brief.doc_key, brief.title);

    // Prove app_documents never leak into knowledge-graph recall!
    let leaked = c.recall("SECRET_APP_TOKEN_991", RecallOpts::text_only(5)).await?;
    assert!(leaked.is_empty(), "app_documents must never pollute graph FTS5");

    // 2. Persist a multi-turn AI assistant thread keyed by step/workflow
    app.append_message(
        "review-step",
        "user",
        "Which services still depend on the legacy queue?",
        json!({ "model": "deepseek-chat" }),
    )
    .await?;
    app.append_message(
        "review-step",
        "assistant",
        "Only WorkerPool-A still reads from RabbitMQ; all other services moved to NATS.",
        json!({ "cited_nodes": ["worker-a"] }),
    )
    .await?;
    let msgs = app.list_messages("review-step", 50, 0).await?;
    assert_eq!(msgs.len(), 2);
    println!("[2] Persisted chat thread `review-step` ({} messages).", msgs.len());

    // 3. Seed two graph nodes and perform an audited mutation (edit + soft-delete)
    let worker = c
        .add_node(
            Node::new("service", "WorkerPool-A", "Background job runner.")
                .slug("worker-a")
                .props(json!({ "queue": "rabbitmq", "status": "active" })),
        )
        .await?;
    let legacy_q = c
        .add_node(
            Node::new("queue", "RabbitMQ Legacy", "Old broker scheduled for retirement.")
                .slug("legacy-rabbit"),
        )
        .await?;

    // Capture `before` snapshot for atomic Undo/Redo
    let target_ids = vec![worker.clone(), legacy_q.clone()];
    let before = app.capture_graph_bundle(&target_ids, &[]).await?;

    // Mutate: migrate WorkerPool-A to NATS and soft-delete RabbitMQ Legacy into Trash
    c.update_node(
        &worker,
        NodeUpdate::merge_props(json!({ "queue": "nats", "status": "migrated" })),
    )
    .await?;
    c.soft_delete_node(&legacy_q).await?;

    let after = app.capture_graph_bundle(&target_ids, &[]).await?;
    app.record_audit_event(NewAuditEvent {
        scope: "migration".into(),
        actor: "alice".into(),
        origin: "manual".into(),
        action: "queue.retire".into(),
        summary: "Migrated WorkerPool-A to NATS and retired RabbitMQ Legacy".into(),
        target_ids,
        meta_json: json!({ "ticket": "PLAT-402" }),
        before,
        after,
        undoable: true,
        linked_event_id: None,
    })
    .await?;

    // Soft-deleted node is invisible to normal lookup & recall, but safely waiting in Trash!
    assert!(c.get_node_by_slug("legacy-rabbit").await?.is_none());
    let hits_after_delete = c.recall("RabbitMQ", RecallOpts::text_only(5)).await?;
    assert!(hits_after_delete.is_empty());
    println!("[3] Soft-deleted `legacy-rabbit`: hidden from recall, preserved in Trash.");

    // 4. Atomic Ctrl+Z Undo — restores BOTH RabbitMQ Legacy AND WorkerPool-A's original props!
    let undone = app.undo_last("alice").await?.expect("undo event");
    assert!(c.get_node_by_slug("legacy-rabbit").await?.is_some());
    let w_restored = c.get_node_by_slug("worker-a").await?.unwrap();
    assert_eq!(w_restored.props.as_ref().unwrap()["queue"], "rabbitmq");
    println!(
        "[4] Atomic Undo (`{}`) restored RabbitMQ Legacy and reverted WorkerPool-A props to queue=rabbitmq.",
        undone.target_event_id
    );

    // 5. Atomic Ctrl+Y Redo — re-applies the migration cleanly
    let _redone = app.redo_last("alice").await?.expect("redo event");
    assert!(c.get_node_by_slug("legacy-rabbit").await?.is_none());
    let w_redone = c.get_node_by_slug("worker-a").await?.unwrap();
    assert_eq!(w_redone.props.as_ref().unwrap()["queue"], "nats");

    let summary = app.audit_summary().await?;
    let events = app.list_audit_events(&AuditFilter::new().scope("migration")).await?;
    let md = app.export_audit_markdown(Some("migration")).await?;
    println!(
        "[5] Atomic Redo complete — {} audit events recorded (can_undo={}, can_redo={}), exported {} bytes of Markdown.",
        events.len(),
        summary.can_undo,
        summary.can_redo,
        md.len()
    );

    println!("OK — Example 02 completed.");
    Ok(())
}
