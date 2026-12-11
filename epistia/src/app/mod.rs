//! Reusable, backend-agnostic application state layer (`epistia::app`).
//!
//! Keeps pure application state (structured documents, persistent chat threads,
//! audit logs, and linear Undo/Redo stacks) strictly separated from the knowledge
//! graph (`node`, `node_fts`, `node_vec`, `recall`, `epistia-ask`, `epistia-view`),
//! while sharing the same database backend (`SqliteStore` in Schema v9, or a future
//! `PostgresStore` implementing both `GraphStore` and `AppStore`).

pub mod model;
pub mod sqlite;
pub mod store;
pub mod undo;

pub use model::{
    AppDocument, AppDocumentInput, AppMessage, AppThread, AuditEvent, AuditFilter, AuditSummary,
    DocumentKindCount, EdgeSnapshot, GraphStateBundle, NewAuditEvent, NodeSnapshot,
    UndoRedoOutcome,
};
pub use store::AppStore;
pub use undo::{capture_graph_bundle, export_audit_markdown, redo_last, undo_last};

use serde_json::Value;

use crate::error::Result;
use crate::Epistia;

/// Namespace-bound handle returned by [`Epistia::app`], providing zero-boilerplate
/// access to Documents, Threads, Audit logs, and atomic Undo/Redo.
pub struct AppHandle<'a> {
    epistia: &'a Epistia,
    store: &'a dyn AppStore,
}

impl<'a> AppHandle<'a> {
    pub(crate) fn new(epistia: &'a Epistia, store: &'a dyn AppStore) -> Self {
        Self { epistia, store }
    }

    pub fn namespace(&self) -> &str {
        self.epistia.namespace()
    }

    pub fn store(&self) -> &dyn AppStore {
        self.store
    }

    // -- DocumentStore --------------------------------------------------------

    pub async fn put_document(&self, doc: AppDocumentInput) -> Result<AppDocument> {
        self.store.put_document(self.namespace(), doc).await
    }

    pub async fn get_document(&self, kind: &str, doc_key: &str) -> Result<Option<AppDocument>> {
        self.store
            .get_document(self.namespace(), kind, doc_key)
            .await
    }

    pub async fn list_documents(
        &self,
        kind: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<AppDocument>> {
        self.store
            .list_documents(self.namespace(), kind, limit, offset)
            .await
    }

    pub async fn list_document_kinds(&self) -> Result<Vec<DocumentKindCount>> {
        self.store.list_document_kinds(self.namespace()).await
    }

    pub async fn delete_document(&self, kind: &str, doc_key: &str) -> Result<bool> {
        self.store
            .delete_document(self.namespace(), kind, doc_key)
            .await
    }

    // -- ThreadStore ----------------------------------------------------------

    pub async fn append_message(
        &self,
        thread_key: &str,
        role: &str,
        content: &str,
        meta_json: Value,
    ) -> Result<AppMessage> {
        self.store
            .append_message(self.namespace(), thread_key, role, content, meta_json)
            .await
    }

    pub async fn patch_message_meta(
        &self,
        message_id: &str,
        merge_patch: Value,
    ) -> Result<Option<AppMessage>> {
        self.store
            .patch_message_meta(self.namespace(), message_id, merge_patch)
            .await
    }

    pub async fn list_messages(
        &self,
        thread_key: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<AppMessage>> {
        self.store
            .list_messages(self.namespace(), thread_key, limit, offset)
            .await
    }

    pub async fn clear_thread(&self, thread_key: &str) -> Result<usize> {
        self.store.clear_thread(self.namespace(), thread_key).await
    }

    pub async fn list_threads(&self) -> Result<Vec<AppThread>> {
        self.store.list_threads(self.namespace()).await
    }

    // -- AuditStore & UndoRedoEngine ------------------------------------------

    pub async fn capture_graph_bundle(
        &self,
        node_ids: &[String],
        extra_edge_ids: &[String],
    ) -> Result<GraphStateBundle> {
        capture_graph_bundle(self.epistia, node_ids, extra_edge_ids).await
    }

    pub async fn record_audit_event(&self, event: NewAuditEvent) -> Result<AuditEvent> {
        self.store.record_audit_event(self.namespace(), event).await
    }

    pub async fn list_audit_events(&self, filter: &AuditFilter) -> Result<Vec<AuditEvent>> {
        self.store.list_audit_events(self.namespace(), filter).await
    }

    pub async fn audit_summary(&self) -> Result<AuditSummary> {
        self.store.audit_summary(self.namespace()).await
    }

    pub async fn undo_last(&self, actor: &str) -> Result<Option<UndoRedoOutcome>> {
        undo_last(self.epistia, actor).await
    }

    pub async fn redo_last(&self, actor: &str) -> Result<Option<UndoRedoOutcome>> {
        redo_last(self.epistia, actor).await
    }

    pub async fn export_audit_markdown(&self, scope: Option<&str>) -> Result<String> {
        export_audit_markdown(self.store, self.namespace(), scope).await
    }
}
