//! Backend-agnostic async `AppStore` trait (separate from `GraphStore`).
//!
//! `SqliteStore` implements `AppStore` over the same SQLite database file (Schema v9);
//! a future `PostgresStore` implements the exact same trait with zero application changes.

use async_trait::async_trait;
use serde_json::Value;

use crate::error::Result;

use super::model::{
    AppDocument, AppDocumentInput, AppMessage, AppThread, AuditEvent, AuditFilter, AuditSummary,
    DocumentKindCount, NewAuditEvent,
};

#[async_trait]
pub trait AppStore: Send + Sync {
    // -- 2.1 DocumentStore ----------------------------------------------------

    /// Upsert a structured application document by `(namespace, kind, doc_key)`.
    async fn put_document(
        &self,
        namespace: &str,
        doc: AppDocumentInput,
    ) -> Result<AppDocument>;

    /// Fetch one application document by `(namespace, kind, doc_key)`.
    async fn get_document(
        &self,
        namespace: &str,
        kind: &str,
        doc_key: &str,
    ) -> Result<Option<AppDocument>>;

    /// List application documents of `kind` in `namespace`, ordered by `updated_at DESC`.
    async fn list_documents(
        &self,
        namespace: &str,
        kind: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<AppDocument>>;

    /// List all distinct document `kind` values and their document counts in `namespace`,
    /// ordered alphabetically by `kind`.
    async fn list_document_kinds(&self, namespace: &str) -> Result<Vec<DocumentKindCount>>;

    /// Delete one application document by `(namespace, kind, doc_key)`. Returns `true` if deleted.
    async fn delete_document(
        &self,
        namespace: &str,
        kind: &str,
        doc_key: &str,
    ) -> Result<bool>;

    // -- 2.2 ThreadStore ------------------------------------------------------

    /// Append a message to `thread_key` (auto-creating the thread if absent and assigning
    /// a monotonically increasing `seq` inside a transaction).
    async fn append_message(
        &self,
        namespace: &str,
        thread_key: &str,
        role: &str,
        content: &str,
        meta_json: Value,
    ) -> Result<AppMessage>;

    /// Atomically apply an RFC 7396 JSON Merge Patch onto `app_messages.meta_json`
    /// without rewriting the thread. Returns `None` if `message_id` is not in `namespace`.
    async fn patch_message_meta(
        &self,
        namespace: &str,
        message_id: &str,
        merge_patch: Value,
    ) -> Result<Option<AppMessage>>;

    /// List messages for `thread_key` in `namespace` ordered by `seq ASC`.
    async fn list_messages(
        &self,
        namespace: &str,
        thread_key: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<AppMessage>>;

    /// Clear all messages in `thread_key` within `namespace`. Returns number of deleted messages.
    async fn clear_thread(&self, namespace: &str, thread_key: &str) -> Result<usize>;

    /// List all threads in `namespace`, ordered by `updated_at DESC`.
    async fn list_threads(&self, namespace: &str) -> Result<Vec<AppThread>>;

    // -- 2.3 AuditStore -------------------------------------------------------

    /// Record a new audit event. For non-undo/redo origins (`origin != "undo" && origin != "redo"`),
    /// atomically invalidates any open redo stack (`redo_invalidated = 1`) in `namespace`.
    async fn record_audit_event(
        &self,
        namespace: &str,
        event: NewAuditEvent,
    ) -> Result<AuditEvent>;

    /// List audit events in `namespace`, newest (`seq DESC`) first, with optional scope/origin filters.
    async fn list_audit_events(
        &self,
        namespace: &str,
        filter: &AuditFilter,
    ) -> Result<Vec<AuditEvent>>;

    /// Fast summary of total events and top Undo/Redo availability for `namespace`.
    async fn audit_summary(&self, namespace: &str) -> Result<AuditSummary>;

    /// Latest undoable event (`undoable = 1 AND undone_at IS NULL`, `seq DESC`).
    async fn next_undoable_event(&self, namespace: &str) -> Result<Option<AuditEvent>>;

    /// Next redoable event (`undoable = 1 AND undone_at IS NOT NULL AND redo_invalidated = 0`, `seq ASC`).
    async fn next_redoable_event(&self, namespace: &str) -> Result<Option<AuditEvent>>;

    /// Mark an event as undone (`undone_at = timestamp, redone_at = NULL`).
    async fn mark_event_undone(
        &self,
        namespace: &str,
        event_id: &str,
        undone_at: &str,
    ) -> Result<bool>;

    /// Mark a previously undone event as redone (`undone_at = NULL, redone_at = timestamp`)
    /// so it re-enters the Undo stack cleanly if the user chooses to undo it again.
    async fn mark_event_redone(
        &self,
        namespace: &str,
        event_id: &str,
        redone_at: &str,
    ) -> Result<bool>;
}
