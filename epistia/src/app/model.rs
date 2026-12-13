//! Backend-agnostic DTOs for the reusable `epistia::app` application layer.
//!
//! Strictly decoupled from SQLite (`rusqlite`) so any future `PostgresStore`
//! implements the exact same `AppStore` trait without changing application code.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model::{BatchReport, EdgeStatus};

// ── 2.1 DocumentStore (`app_documents`) ───────────────────────────────────────

/// Input payload for `AppStore::put_document` (upsert by `(namespace, kind, doc_key)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppDocumentInput {
    pub kind: String,
    pub doc_key: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub body_text: String,
    #[serde(default = "default_json_object")]
    pub data_json: Value,
}

impl AppDocumentInput {
    pub fn new(kind: impl Into<String>, doc_key: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            doc_key: doc_key.into(),
            title: String::new(),
            body_text: String::new(),
            data_json: default_json_object(),
        }
    }

    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = title.into();
        self
    }

    pub fn body_text(mut self, body_text: impl Into<String>) -> Self {
        self.body_text = body_text.into();
        self
    }

    pub fn data_json(mut self, data_json: Value) -> Self {
        self.data_json = data_json;
        self
    }
}

/// Persisted application document stored in `app_documents` (isolated from the knowledge graph).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppDocument {
    pub namespace: String,
    pub kind: String,
    pub doc_key: String,
    pub title: String,
    pub body_text: String,
    pub data_json: Value,
    pub updated_at: String,
}

/// Summary count of application documents grouped by `kind` within a namespace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentKindCount {
    pub kind: String,
    pub count: usize,
}

// ── 2.2 ThreadStore (`app_threads` + `app_messages`) ──────────────────────────

/// Persistent conversation thread bound to a domain context key within a namespace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppThread {
    pub id: String,
    pub namespace: String,
    pub thread_key: String,
    pub title: String,
    pub meta_json: Value,
    pub message_count: usize,
    pub created_at: String,
    pub updated_at: String,
}

/// One ordered message inside an `AppThread`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppMessage {
    pub id: String,
    pub thread_id: String,
    pub thread_key: String,
    pub seq: i64,
    pub role: String,
    pub content: String,
    pub meta_json: Value,
    pub created_at: String,
}

// ── 2.3 AuditStore + GraphStateBundle + UndoRedoEngine ────────────────────────

/// Complete serializable snapshot of one graph node (including `slug`, `props`, `deleted_at`)
/// used inside `GraphStateBundle` for atomic Undo/Redo transitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeSnapshot {
    pub id: String,
    pub kind: String,
    pub label: String,
    #[serde(default)]
    pub slug: Option<String>,
    pub body: String,
    pub confidence: f64,
    #[serde(default)]
    pub source_id: Option<String>,
    pub layer: String,
    #[serde(default)]
    pub props: Option<Value>,
    #[serde(default)]
    pub deleted_at: Option<String>,
    #[serde(default)]
    pub valid_from: Option<String>,
    #[serde(default)]
    pub valid_until: Option<String>,
}

/// Complete serializable snapshot of one graph edge for atomic Undo/Redo transitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeSnapshot {
    pub id: String,
    pub src: String,
    pub dst: String,
    pub rel_id: String,
    pub weight: f64,
    #[serde(default)]
    pub judge_p: Option<f64>,
    pub status: EdgeStatus,
    #[serde(default)]
    pub evidence: Option<String>,
    #[serde(default)]
    pub valid_from: Option<String>,
    #[serde(default)]
    pub valid_until: Option<String>,
    pub layer: String,
    #[serde(default)]
    pub props: Option<Value>,
}

/// Serializable snapshot of one reversible `node_alias` link for Undo/Redo (Schema v10).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeAliasSnapshot {
    pub alias_id: String,
    pub canonical_id: String,
    #[serde(default)]
    pub source_id: Option<String>,
    #[serde(default)]
    pub judge_p: Option<f64>,
    #[serde(default)]
    pub decision_id: Option<String>,
}

/// Captured subset of graph state (`before` or `after` an audited mutation).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GraphStateBundle {
    #[serde(default)]
    pub nodes: Vec<NodeSnapshot>,
    #[serde(default)]
    pub edges: Vec<EdgeSnapshot>,
    #[serde(default)]
    pub aliases: Vec<NodeAliasSnapshot>,
}

/// Input payload for recording a new application audit event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewAuditEvent {
    pub scope: String,
    pub actor: String,
    /// `'manual' | 'ai' | 'undo' | 'redo'`
    pub origin: String,
    pub action: String,
    pub summary: String,
    #[serde(default)]
    pub target_ids: Vec<String>,
    #[serde(default = "default_json_object")]
    pub meta_json: Value,
    #[serde(default)]
    pub before: GraphStateBundle,
    #[serde(default)]
    pub after: GraphStateBundle,
    #[serde(default = "default_true")]
    pub undoable: bool,
    #[serde(default)]
    pub linked_event_id: Option<String>,
}

/// Persisted audit event row from `app_audit_events`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditEvent {
    pub seq: i64,
    pub id: String,
    pub namespace: String,
    pub scope: String,
    pub actor: String,
    pub origin: String,
    pub action: String,
    pub summary: String,
    pub target_ids: Vec<String>,
    pub meta_json: Value,
    pub before: GraphStateBundle,
    pub after: GraphStateBundle,
    pub undoable: bool,
    pub undone_at: Option<String>,
    pub redone_at: Option<String>,
    pub redo_invalidated: bool,
    pub linked_event_id: Option<String>,
    pub created_at: String,
}

/// Filter and pagination options for `AppStore::list_audit_events`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditFilter {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub origin: Option<String>,
    #[serde(default = "default_audit_limit")]
    pub limit: usize,
    #[serde(default)]
    pub offset: usize,
}

impl Default for AuditFilter {
    fn default() -> Self {
        Self {
            scope: None,
            origin: None,
            limit: default_audit_limit(),
            offset: 0,
        }
    }
}

impl AuditFilter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn scope(mut self, scope: impl Into<String>) -> Self {
        self.scope = Some(scope.into());
        self
    }

    pub fn origin(mut self, origin: impl Into<String>) -> Self {
        self.origin = Some(origin.into());
        self
    }

    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }

    pub fn offset(mut self, offset: usize) -> Self {
        self.offset = offset;
        self
    }
}

/// Lightweight status summary powering UI Undo/Redo buttons and audit counters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditSummary {
    pub total_events: usize,
    pub can_undo: bool,
    pub undo_summary: Option<String>,
    pub undo_scope: Option<String>,
    pub can_redo: bool,
    pub redo_summary: Option<String>,
    pub redo_scope: Option<String>,
}

/// Outcome returned by `undo_last` / `redo_last`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndoRedoOutcome {
    /// Original event ID that was undone or redone.
    pub target_event_id: String,
    /// Newly recorded `'undo'` or `'redo'` audit trail event ID.
    pub audit_event_id: String,
    pub summary: String,
    pub scope: String,
    pub batch_report: BatchReport,
}

fn default_json_object() -> Value {
    Value::Object(serde_json::Map::new())
}

fn default_true() -> bool {
    true
}

fn default_audit_limit() -> usize {
    50
}
