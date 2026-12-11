//! `AppStore` implementation on `SqliteStore` (Schema v9, same SQLite file as `GraphStore`).

use async_trait::async_trait;
use rusqlite::{OptionalExtension, TransactionBehavior};
use serde_json::Value;
use uuid::Uuid;

use crate::error::{Error, Result};
use crate::store::SqliteStore;
use crate::temporal::now_utc_iso;

use super::model::{
    AppDocument, AppDocumentInput, AppMessage, AppThread, AuditEvent, AuditFilter, AuditSummary,
    DocumentKindCount, GraphStateBundle, NewAuditEvent,
};
use super::store::AppStore;

fn serialize_json_object(v: &Value, field: &str) -> Result<String> {
    if !v.is_object() {
        return Err(Error::Other(format!("{field} must be a JSON object")));
    }
    serde_json::to_string(v).map_err(|e| Error::Other(format!("{field} serialization: {e}")))
}

fn parse_json_or_empty_obj(raw: String) -> Value {
    serde_json::from_str(&raw).unwrap_or_else(|_| Value::Object(serde_json::Map::new()))
}

fn audit_event_from_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<AuditEvent> {
    let target_ids_raw: String = r.get(8)?;
    let meta_raw: String = r.get(9)?;
    let before_raw: String = r.get(10)?;
    let after_raw: String = r.get(11)?;
    Ok(AuditEvent {
        seq: r.get(0)?,
        id: r.get(1)?,
        namespace: r.get(2)?,
        scope: r.get(3)?,
        actor: r.get(4)?,
        origin: r.get(5)?,
        action: r.get(6)?,
        summary: r.get(7)?,
        target_ids: serde_json::from_str(&target_ids_raw).unwrap_or_default(),
        meta_json: parse_json_or_empty_obj(meta_raw),
        before: serde_json::from_str::<GraphStateBundle>(&before_raw).unwrap_or_default(),
        after: serde_json::from_str::<GraphStateBundle>(&after_raw).unwrap_or_default(),
        undoable: r.get::<_, i64>(12)? != 0,
        undone_at: r.get(13)?,
        redone_at: r.get(14)?,
        redo_invalidated: r.get::<_, i64>(15)? != 0,
        linked_event_id: r.get(16)?,
        created_at: r.get(17)?,
    })
}

const AUDIT_SELECT_COLS: &str =
    "seq, id, namespace, scope, actor, origin, action, summary, target_ids_json, meta_json,
     before_json, after_json, undoable, undone_at, redone_at, redo_invalidated, linked_event_id, created_at";

impl SqliteStore {
    fn app_put_document(&self, namespace: &str, doc: AppDocumentInput) -> Result<AppDocument> {
        let kind = doc.kind.trim();
        let doc_key = doc.doc_key.trim();
        if kind.is_empty() || doc_key.is_empty() {
            return Err(Error::Other(
                "put_document requires non-empty kind and doc_key".into(),
            ));
        }
        let data_str = serialize_json_object(&doc.data_json, "data_json")?;
        let now = now_utc_iso();
        let conn = self.conn();
        conn.execute(
            "INSERT INTO app_documents(namespace, kind, doc_key, title, body_text, data_json, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(namespace, kind, doc_key) DO UPDATE SET
               title = excluded.title,
               body_text = excluded.body_text,
               data_json = excluded.data_json,
               updated_at = excluded.updated_at",
            rusqlite::params![namespace, kind, doc_key, doc.title, doc.body_text, data_str, now],
        )?;
        Ok(AppDocument {
            namespace: namespace.to_string(),
            kind: kind.to_string(),
            doc_key: doc_key.to_string(),
            title: doc.title,
            body_text: doc.body_text,
            data_json: doc.data_json,
            updated_at: now,
        })
    }

    fn app_get_document(
        &self,
        namespace: &str,
        kind: &str,
        doc_key: &str,
    ) -> Result<Option<AppDocument>> {
        let conn = self.conn();
        conn.query_row(
            "SELECT namespace, kind, doc_key, title, body_text, data_json, updated_at
             FROM app_documents
             WHERE namespace = ?1 AND kind = ?2 AND doc_key = ?3",
            rusqlite::params![namespace, kind.trim(), doc_key.trim()],
            |r| {
                Ok(AppDocument {
                    namespace: r.get(0)?,
                    kind: r.get(1)?,
                    doc_key: r.get(2)?,
                    title: r.get(3)?,
                    body_text: r.get(4)?,
                    data_json: parse_json_or_empty_obj(r.get(5)?),
                    updated_at: r.get(6)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    fn app_list_documents(
        &self,
        namespace: &str,
        kind: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<AppDocument>> {
        let lim = limit.clamp(1, 5_000) as i64;
        let off = offset as i64;
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT namespace, kind, doc_key, title, body_text, data_json, updated_at
             FROM app_documents
             WHERE namespace = ?1 AND kind = ?2
             ORDER BY updated_at DESC, doc_key ASC
             LIMIT ?3 OFFSET ?4",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![namespace, kind.trim(), lim, off], |r| {
                Ok(AppDocument {
                    namespace: r.get(0)?,
                    kind: r.get(1)?,
                    doc_key: r.get(2)?,
                    title: r.get(3)?,
                    body_text: r.get(4)?,
                    data_json: parse_json_or_empty_obj(r.get(5)?),
                    updated_at: r.get(6)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    fn app_list_document_kinds(&self, namespace: &str) -> Result<Vec<DocumentKindCount>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT kind, COUNT(*)
             FROM app_documents
             WHERE namespace = ?1
             GROUP BY kind
             ORDER BY kind ASC",
        )?;
        let rows = stmt
            .query_map([namespace], |r| {
                let count: i64 = r.get(1)?;
                Ok(DocumentKindCount {
                    kind: r.get(0)?,
                    count: count.max(0) as usize,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    fn app_delete_document(
        &self,
        namespace: &str,
        kind: &str,
        doc_key: &str,
    ) -> Result<bool> {
        let n = self.conn().execute(
            "DELETE FROM app_documents WHERE namespace = ?1 AND kind = ?2 AND doc_key = ?3",
            rusqlite::params![namespace, kind.trim(), doc_key.trim()],
        )?;
        Ok(n > 0)
    }

    fn app_append_message(
        &self,
        namespace: &str,
        thread_key: &str,
        role: &str,
        content: &str,
        meta_json: Value,
    ) -> Result<AppMessage> {
        let tkey = thread_key.trim();
        let role_t = role.trim();
        if tkey.is_empty() {
            return Err(Error::Other("append_message requires non-empty thread_key".into()));
        }
        if role_t.is_empty() {
            return Err(Error::Other("append_message requires non-empty role".into()));
        }
        let meta_str = serialize_json_object(&meta_json, "meta_json")?;
        let now = now_utc_iso();
        let mut conn = self.conn();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let thread_id: String = match tx
            .query_row(
                "SELECT id FROM app_threads WHERE namespace = ?1 AND thread_key = ?2",
                rusqlite::params![namespace, tkey],
                |r| r.get::<_, String>(0),
            )
            .optional()?
        {
            Some(tid) => tid,
            None => {
                let tid = Uuid::now_v7().to_string();
                tx.execute(
                    "INSERT INTO app_threads(id, namespace, thread_key, title, meta_json, created_at, updated_at)
                     VALUES (?1, ?2, ?3, '', '{}', ?4, ?4)",
                    rusqlite::params![tid, namespace, tkey, now],
                )?;
                tid
            }
        };

        let next_seq: i64 = tx.query_row(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM app_messages WHERE thread_id = ?1",
            [&thread_id],
            |r| r.get(0),
        )?;
        let msg_id = Uuid::now_v7().to_string();
        tx.execute(
            "INSERT INTO app_messages(id, thread_id, seq, role, content, meta_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![msg_id, thread_id, next_seq, role_t, content, meta_str, now],
        )?;
        tx.execute(
            "UPDATE app_threads SET updated_at = ?2 WHERE id = ?1",
            rusqlite::params![thread_id, now],
        )?;
        tx.commit()?;
        Ok(AppMessage {
            id: msg_id,
            thread_id,
            thread_key: tkey.to_string(),
            seq: next_seq,
            role: role_t.to_string(),
            content: content.to_string(),
            meta_json,
            created_at: now,
        })
    }

    fn app_patch_message_meta(
        &self,
        namespace: &str,
        message_id: &str,
        merge_patch: Value,
    ) -> Result<Option<AppMessage>> {
        let patch_str = serialize_json_object(&merge_patch, "merge_patch")?;
        let now = now_utc_iso();
        let mut conn = self.conn();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let meta_info: Option<(String, String)> = tx
            .query_row(
                "SELECT m.thread_id, t.thread_key
                 FROM app_messages m
                 JOIN app_threads t ON t.id = m.thread_id
                 WHERE m.id = ?1 AND t.namespace = ?2",
                rusqlite::params![message_id, namespace],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((thread_id, thread_key)) = meta_info else {
            return Ok(None);
        };
        tx.execute(
            "UPDATE app_messages
             SET meta_json = json_patch(COALESCE(meta_json, '{}'), ?2)
             WHERE id = ?1",
            rusqlite::params![message_id, patch_str],
        )?;
        tx.execute(
            "UPDATE app_threads SET updated_at = ?2 WHERE id = ?1",
            rusqlite::params![thread_id, now],
        )?;
        let updated = tx.query_row(
            "SELECT id, thread_id, seq, role, content, meta_json, created_at
             FROM app_messages WHERE id = ?1",
            [message_id],
            |r| {
                Ok(AppMessage {
                    id: r.get(0)?,
                    thread_id: r.get(1)?,
                    thread_key: thread_key.clone(),
                    seq: r.get(2)?,
                    role: r.get(3)?,
                    content: r.get(4)?,
                    meta_json: parse_json_or_empty_obj(r.get(5)?),
                    created_at: r.get(6)?,
                })
            },
        )?;
        tx.commit()?;
        Ok(Some(updated))
    }

    fn app_list_messages(
        &self,
        namespace: &str,
        thread_key: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<AppMessage>> {
        let tkey = thread_key.trim();
        let lim = limit.clamp(1, 5_000) as i64;
        let off = offset as i64;
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT m.id, m.thread_id, t.thread_key, m.seq, m.role, m.content, m.meta_json, m.created_at
             FROM app_messages m
             JOIN app_threads t ON t.id = m.thread_id
             WHERE t.namespace = ?1 AND t.thread_key = ?2
             ORDER BY m.seq ASC
             LIMIT ?3 OFFSET ?4",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![namespace, tkey, lim, off], |r| {
                Ok(AppMessage {
                    id: r.get(0)?,
                    thread_id: r.get(1)?,
                    thread_key: r.get(2)?,
                    seq: r.get(3)?,
                    role: r.get(4)?,
                    content: r.get(5)?,
                    meta_json: parse_json_or_empty_obj(r.get(6)?),
                    created_at: r.get(7)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    fn app_clear_thread(&self, namespace: &str, thread_key: &str) -> Result<usize> {
        let tkey = thread_key.trim();
        let now = now_utc_iso();
        let mut conn = self.conn();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let tid: Option<String> = tx
            .query_row(
                "SELECT id FROM app_threads WHERE namespace = ?1 AND thread_key = ?2",
                rusqlite::params![namespace, tkey],
                |r| r.get(0),
            )
            .optional()?;
        let Some(thread_id) = tid else {
            return Ok(0);
        };
        let deleted = tx.execute("DELETE FROM app_messages WHERE thread_id = ?1", [&thread_id])?;
        tx.execute(
            "UPDATE app_threads SET updated_at = ?2 WHERE id = ?1",
            rusqlite::params![thread_id, now],
        )?;
        tx.commit()?;
        Ok(deleted)
    }

    fn app_list_threads(&self, namespace: &str) -> Result<Vec<AppThread>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT t.id, t.namespace, t.thread_key, t.title, t.meta_json,
                    (SELECT COUNT(*) FROM app_messages m WHERE m.thread_id = t.id) AS msg_count,
                    t.created_at, t.updated_at
             FROM app_threads t
             WHERE t.namespace = ?1
             ORDER BY t.updated_at DESC, t.thread_key ASC",
        )?;
        let rows = stmt
            .query_map([namespace], |r| {
                Ok(AppThread {
                    id: r.get(0)?,
                    namespace: r.get(1)?,
                    thread_key: r.get(2)?,
                    title: r.get(3)?,
                    meta_json: parse_json_or_empty_obj(r.get(4)?),
                    message_count: (r.get::<_, i64>(5)?.max(0)) as usize,
                    created_at: r.get(6)?,
                    updated_at: r.get(7)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    fn app_record_audit_event(
        &self,
        namespace: &str,
        event: NewAuditEvent,
    ) -> Result<AuditEvent> {
        let target_ids_json = serde_json::to_string(&event.target_ids)
            .map_err(|e| Error::Other(format!("target_ids serialization: {e}")))?;
        let meta_json = serialize_json_object(&event.meta_json, "meta_json")?;
        let before_json = serde_json::to_string(&event.before)
            .map_err(|e| Error::Other(format!("before bundle serialization: {e}")))?;
        let after_json = serde_json::to_string(&event.after)
            .map_err(|e| Error::Other(format!("after bundle serialization: {e}")))?;
        let id = Uuid::now_v7().to_string();
        let now = now_utc_iso();
        let origin = event.origin.trim().to_string();
        let invalidates_redo = origin != "undo" && origin != "redo";

        let mut conn = self.conn();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        if invalidates_redo {
            tx.execute(
                "UPDATE app_audit_events
                 SET redo_invalidated = 1
                 WHERE namespace = ?1 AND undone_at IS NOT NULL AND redo_invalidated = 0",
                [namespace],
            )?;
        }
        tx.execute(
            "INSERT INTO app_audit_events(
               id, namespace, scope, actor, origin, action, summary,
               target_ids_json, meta_json, before_json, after_json,
               undoable, linked_event_id, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
            rusqlite::params![
                id,
                namespace,
                event.scope,
                event.actor,
                origin,
                event.action,
                event.summary,
                target_ids_json,
                meta_json,
                before_json,
                after_json,
                if event.undoable { 1i64 } else { 0i64 },
                event.linked_event_id,
                now
            ],
        )?;
        let seq = tx.last_insert_rowid();
        tx.commit()?;

        Ok(AuditEvent {
            seq,
            id,
            namespace: namespace.to_string(),
            scope: event.scope,
            actor: event.actor,
            origin,
            action: event.action,
            summary: event.summary,
            target_ids: event.target_ids,
            meta_json: event.meta_json,
            before: event.before,
            after: event.after,
            undoable: event.undoable,
            undone_at: None,
            redone_at: None,
            redo_invalidated: false,
            linked_event_id: event.linked_event_id,
            created_at: now,
        })
    }

    fn app_list_audit_events(
        &self,
        namespace: &str,
        filter: &AuditFilter,
    ) -> Result<Vec<AuditEvent>> {
        let mut clauses = vec!["namespace = ?1".to_string()];
        let mut params: Vec<Box<dyn rusqlite::ToSql>> = vec![Box::new(namespace.to_string())];
        if let Some(sc) = filter.scope.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            params.push(Box::new(sc.to_string()));
            clauses.push(format!("scope = ?{}", params.len()));
        }
        if let Some(orig) = filter.origin.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            params.push(Box::new(orig.to_string()));
            clauses.push(format!("origin = ?{}", params.len()));
        }
        let lim = filter.limit.clamp(1, 5_000) as i64;
        let off = filter.offset as i64;
        params.push(Box::new(lim));
        let lim_p = params.len();
        params.push(Box::new(off));
        let off_p = params.len();

        let sql = format!(
            "SELECT {AUDIT_SELECT_COLS}
             FROM app_audit_events
             WHERE {}
             ORDER BY seq DESC
             LIMIT ?{lim_p} OFFSET ?{off_p}",
            clauses.join(" AND ")
        );
        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let refs: Vec<&dyn rusqlite::ToSql> = params.iter().map(|p| p.as_ref()).collect();
        let rows = stmt
            .query_map(refs.as_slice(), audit_event_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    fn app_audit_summary(&self, namespace: &str) -> Result<AuditSummary> {
        let conn = self.conn();
        let total_events: i64 = conn.query_row(
            "SELECT COUNT(*) FROM app_audit_events WHERE namespace = ?1",
            [namespace],
            |r| r.get(0),
        )?;
        let undo_top: Option<(String, String)> = conn
            .query_row(
                "SELECT summary, scope FROM app_audit_events
                 WHERE namespace = ?1 AND undoable = 1 AND undone_at IS NULL
                 ORDER BY seq DESC LIMIT 1",
                [namespace],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let redo_top: Option<(String, String)> = conn
            .query_row(
                "SELECT summary, scope FROM app_audit_events
                 WHERE namespace = ?1 AND undoable = 1 AND undone_at IS NOT NULL AND redo_invalidated = 0
                 ORDER BY seq ASC LIMIT 1",
                [namespace],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        Ok(AuditSummary {
            total_events: total_events.max(0) as usize,
            can_undo: undo_top.is_some(),
            undo_summary: undo_top.as_ref().map(|(s, _)| s.clone()),
            undo_scope: undo_top.map(|(_, sc)| sc),
            can_redo: redo_top.is_some(),
            redo_summary: redo_top.as_ref().map(|(s, _)| s.clone()),
            redo_scope: redo_top.map(|(_, sc)| sc),
        })
    }

    fn app_next_undoable_event(&self, namespace: &str) -> Result<Option<AuditEvent>> {
        let conn = self.conn();
        let sql = format!(
            "SELECT {AUDIT_SELECT_COLS}
             FROM app_audit_events
             WHERE namespace = ?1 AND undoable = 1 AND undone_at IS NULL
             ORDER BY seq DESC LIMIT 1"
        );
        conn.query_row(&sql, [namespace], audit_event_from_row)
            .optional()
            .map_err(Into::into)
    }

    fn app_next_redoable_event(&self, namespace: &str) -> Result<Option<AuditEvent>> {
        let conn = self.conn();
        let sql = format!(
            "SELECT {AUDIT_SELECT_COLS}
             FROM app_audit_events
             WHERE namespace = ?1 AND undoable = 1 AND undone_at IS NOT NULL AND redo_invalidated = 0
             ORDER BY seq ASC LIMIT 1"
        );
        conn.query_row(&sql, [namespace], audit_event_from_row)
            .optional()
            .map_err(Into::into)
    }

    fn app_mark_event_undone(
        &self,
        namespace: &str,
        event_id: &str,
        undone_at: &str,
    ) -> Result<bool> {
        let n = self.conn().execute(
            "UPDATE app_audit_events
             SET undone_at = ?3, redone_at = NULL
             WHERE namespace = ?1 AND id = ?2",
            rusqlite::params![namespace, event_id, undone_at],
        )?;
        Ok(n > 0)
    }

    fn app_mark_event_redone(
        &self,
        namespace: &str,
        event_id: &str,
        redone_at: &str,
    ) -> Result<bool> {
        let n = self.conn().execute(
            "UPDATE app_audit_events
             SET undone_at = NULL, redone_at = ?3
             WHERE namespace = ?1 AND id = ?2",
            rusqlite::params![namespace, event_id, redone_at],
        )?;
        Ok(n > 0)
    }
}

#[async_trait]
impl AppStore for SqliteStore {
    async fn put_document(
        &self,
        namespace: &str,
        doc: AppDocumentInput,
    ) -> Result<AppDocument> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.app_put_document(&ns, doc)).await?
    }

    async fn get_document(
        &self,
        namespace: &str,
        kind: &str,
        doc_key: &str,
    ) -> Result<Option<AppDocument>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let kind = kind.to_string();
        let doc_key = doc_key.to_string();
        tokio::task::spawn_blocking(move || s.app_get_document(&ns, &kind, &doc_key)).await?
    }

    async fn list_documents(
        &self,
        namespace: &str,
        kind: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<AppDocument>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let kind = kind.to_string();
        tokio::task::spawn_blocking(move || s.app_list_documents(&ns, &kind, limit, offset))
            .await?
    }

    async fn list_document_kinds(&self, namespace: &str) -> Result<Vec<DocumentKindCount>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.app_list_document_kinds(&ns)).await?
    }

    async fn delete_document(
        &self,
        namespace: &str,
        kind: &str,
        doc_key: &str,
    ) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let kind = kind.to_string();
        let doc_key = doc_key.to_string();
        tokio::task::spawn_blocking(move || s.app_delete_document(&ns, &kind, &doc_key)).await?
    }

    async fn append_message(
        &self,
        namespace: &str,
        thread_key: &str,
        role: &str,
        content: &str,
        meta_json: Value,
    ) -> Result<AppMessage> {
        let s = self.clone();
        let ns = namespace.to_string();
        let thread_key = thread_key.to_string();
        let role = role.to_string();
        let content = content.to_string();
        tokio::task::spawn_blocking(move || {
            s.app_append_message(&ns, &thread_key, &role, &content, meta_json)
        })
        .await?
    }

    async fn patch_message_meta(
        &self,
        namespace: &str,
        message_id: &str,
        merge_patch: Value,
    ) -> Result<Option<AppMessage>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let message_id = message_id.to_string();
        tokio::task::spawn_blocking(move || {
            s.app_patch_message_meta(&ns, &message_id, merge_patch)
        })
        .await?
    }

    async fn list_messages(
        &self,
        namespace: &str,
        thread_key: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<AppMessage>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let thread_key = thread_key.to_string();
        tokio::task::spawn_blocking(move || s.app_list_messages(&ns, &thread_key, limit, offset))
            .await?
    }

    async fn clear_thread(&self, namespace: &str, thread_key: &str) -> Result<usize> {
        let s = self.clone();
        let ns = namespace.to_string();
        let thread_key = thread_key.to_string();
        tokio::task::spawn_blocking(move || s.app_clear_thread(&ns, &thread_key)).await?
    }

    async fn list_threads(&self, namespace: &str) -> Result<Vec<AppThread>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.app_list_threads(&ns)).await?
    }

    async fn record_audit_event(
        &self,
        namespace: &str,
        event: NewAuditEvent,
    ) -> Result<AuditEvent> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.app_record_audit_event(&ns, event)).await?
    }

    async fn list_audit_events(
        &self,
        namespace: &str,
        filter: &AuditFilter,
    ) -> Result<Vec<AuditEvent>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let f = filter.clone();
        tokio::task::spawn_blocking(move || s.app_list_audit_events(&ns, &f)).await?
    }

    async fn audit_summary(&self, namespace: &str) -> Result<AuditSummary> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.app_audit_summary(&ns)).await?
    }

    async fn next_undoable_event(&self, namespace: &str) -> Result<Option<AuditEvent>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.app_next_undoable_event(&ns)).await?
    }

    async fn next_redoable_event(&self, namespace: &str) -> Result<Option<AuditEvent>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.app_next_redoable_event(&ns)).await?
    }

    async fn mark_event_undone(
        &self,
        namespace: &str,
        event_id: &str,
        undone_at: &str,
    ) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let eid = event_id.to_string();
        let ts = undone_at.to_string();
        tokio::task::spawn_blocking(move || s.app_mark_event_undone(&ns, &eid, &ts)).await?
    }

    async fn mark_event_redone(
        &self,
        namespace: &str,
        event_id: &str,
        redone_at: &str,
    ) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let eid = event_id.to_string();
        let ts = redone_at.to_string();
        tokio::task::spawn_blocking(move || s.app_mark_event_redone(&ns, &eid, &ts)).await?
    }
}
