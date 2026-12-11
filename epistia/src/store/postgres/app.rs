//! Native async `AppStore` implementation on [`PostgresStore`] (Schema v9).
//!
//! Uses `JSONB` for `data_json` / `meta_json` / `before_json` / `after_json` and
//! row-level locking (`SELECT ... FOR UPDATE`) on `app_threads` for strict monotonic `seq`.

use async_trait::async_trait;
use serde_json::Value;
use uuid::Uuid;

use crate::app::model::{
    AppDocument, AppDocumentInput, AppMessage, AppThread, AuditEvent, AuditFilter, AuditSummary,
    DocumentKindCount, GraphStateBundle, NewAuditEvent,
};
use crate::app::store::AppStore;
use crate::error::{Error, Result};
use crate::temporal::now_utc_iso;

use super::{pg_err, rfc7396_merge_patch, PostgresStore};

const AUDIT_COLS: &str =
    "seq, id, namespace, scope, actor, origin, action, summary, target_ids_json, meta_json,
     before_json, after_json, undoable, undone_at, redone_at, redo_invalidated, linked_event_id, created_at";

fn ensure_json_object(v: &Value, field: &str) -> Result<()> {
    if !v.is_object() {
        return Err(Error::Other(format!("{field} must be a JSON object")));
    }
    Ok(())
}

fn audit_event_from_row(r: &tokio_postgres::Row) -> AuditEvent {
    let target_ids_val: Value = r.get(8);
    let meta_json: Value = r.get(9);
    let before_val: Value = r.get(10);
    let after_val: Value = r.get(11);
    AuditEvent {
        seq: r.get(0),
        id: r.get(1),
        namespace: r.get(2),
        scope: r.get(3),
        actor: r.get(4),
        origin: r.get(5),
        action: r.get(6),
        summary: r.get(7),
        target_ids: serde_json::from_value(target_ids_val).unwrap_or_default(),
        meta_json,
        before: serde_json::from_value::<GraphStateBundle>(before_val).unwrap_or_default(),
        after: serde_json::from_value::<GraphStateBundle>(after_val).unwrap_or_default(),
        undoable: r.get::<_, i32>(12) != 0,
        undone_at: r.get(13),
        redone_at: r.get(14),
        redo_invalidated: r.get::<_, i32>(15) != 0,
        linked_event_id: r.get(16),
        created_at: r.get(17),
    }
}

#[async_trait]
impl AppStore for PostgresStore {
    // ── 2.1 DocumentStore ────────────────────────────────────────────────────

    async fn put_document(
        &self,
        namespace: &str,
        doc: AppDocumentInput,
    ) -> Result<AppDocument> {
        let kind = doc.kind.trim();
        let doc_key = doc.doc_key.trim();
        if kind.is_empty() || doc_key.is_empty() {
            return Err(Error::Other(
                "put_document requires non-empty kind and doc_key".into(),
            ));
        }
        ensure_json_object(&doc.data_json, "data_json")?;
        let now = now_utc_iso();
        let client = self.client().await?;
        client
            .execute(
                "INSERT INTO app_documents(namespace, kind, doc_key, title, body_text, data_json, updated_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7)
                 ON CONFLICT(namespace, kind, doc_key) DO UPDATE SET
                   title = excluded.title,
                   body_text = excluded.body_text,
                   data_json = excluded.data_json,
                   updated_at = excluded.updated_at",
                &[
                    &namespace,
                    &kind,
                    &doc_key,
                    &doc.title,
                    &doc.body_text,
                    &doc.data_json,
                    &now,
                ],
            )
            .await
            .map_err(pg_err)?;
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

    async fn get_document(
        &self,
        namespace: &str,
        kind: &str,
        doc_key: &str,
    ) -> Result<Option<AppDocument>> {
        let client = self.client().await?;
        let k = kind.trim();
        let dk = doc_key.trim();
        let row = client
            .query_opt(
                "SELECT namespace, kind, doc_key, title, body_text, data_json, updated_at
                 FROM app_documents
                 WHERE namespace = $1 AND kind = $2 AND doc_key = $3",
                &[&namespace, &k, &dk],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.map(|r| AppDocument {
            namespace: r.get(0),
            kind: r.get(1),
            doc_key: r.get(2),
            title: r.get(3),
            body_text: r.get(4),
            data_json: r.get(5),
            updated_at: r.get(6),
        }))
    }

    async fn list_documents(
        &self,
        namespace: &str,
        kind: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<AppDocument>> {
        let client = self.client().await?;
        let k = kind.trim();
        let lim = limit.clamp(1, 5_000) as i64;
        let off = offset as i64;
        let rows = client
            .query(
                "SELECT namespace, kind, doc_key, title, body_text, data_json, updated_at
                 FROM app_documents
                 WHERE namespace = $1 AND kind = $2
                 ORDER BY updated_at DESC, doc_key ASC
                 LIMIT $3 OFFSET $4",
                &[&namespace, &k, &lim, &off],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .into_iter()
            .map(|r| AppDocument {
                namespace: r.get(0),
                kind: r.get(1),
                doc_key: r.get(2),
                title: r.get(3),
                body_text: r.get(4),
                data_json: r.get(5),
                updated_at: r.get(6),
            })
            .collect())
    }

    async fn list_document_kinds(&self, namespace: &str) -> Result<Vec<DocumentKindCount>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT kind, COUNT(*) FROM app_documents
                 WHERE namespace = $1
                 GROUP BY kind
                 ORDER BY kind ASC",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .into_iter()
            .map(|r| DocumentKindCount {
                kind: r.get(0),
                count: r.get::<_, i64>(1).max(0) as usize,
            })
            .collect())
    }

    async fn delete_document(
        &self,
        namespace: &str,
        kind: &str,
        doc_key: &str,
    ) -> Result<bool> {
        let client = self.client().await?;
        let k = kind.trim();
        let dk = doc_key.trim();
        let n = client
            .execute(
                "DELETE FROM app_documents
                 WHERE namespace = $1 AND kind = $2 AND doc_key = $3",
                &[&namespace, &k, &dk],
            )
            .await
            .map_err(pg_err)?;
        Ok(n > 0)
    }

    // ── 2.2 ThreadStore ──────────────────────────────────────────────────────

    async fn append_message(
        &self,
        namespace: &str,
        thread_key: &str,
        role: &str,
        content: &str,
        meta_json: Value,
    ) -> Result<AppMessage> {
        let tk = thread_key.trim();
        let r_clean = role.trim();
        if tk.is_empty() || r_clean.is_empty() {
            return Err(Error::Other(
                "append_message requires non-empty thread_key and role".into(),
            ));
        }
        ensure_json_object(&meta_json, "meta_json")?;
        let now = now_utc_iso();
        let mut client = self.client().await?;
        let tx = client.transaction().await.map_err(pg_err)?;

        let new_tid = Uuid::now_v7().to_string();
        tx.execute(
            "INSERT INTO app_threads(id, namespace, thread_key, title, meta_json, created_at, updated_at)
             VALUES ($1, $2, $3, '', '{}'::jsonb, $4, $4)
             ON CONFLICT(namespace, thread_key) DO NOTHING",
            &[&new_tid, &namespace, &tk, &now],
        )
        .await
        .map_err(pg_err)?;

        // Lock thread row to guarantee strictly monotonic seq under concurrent writers
        let thread_id: String = tx
            .query_one(
                "SELECT id FROM app_threads WHERE namespace = $1 AND thread_key = $2 FOR UPDATE",
                &[&namespace, &tk],
            )
            .await
            .map_err(pg_err)?
            .get(0);

        let next_seq: i64 = tx
            .query_one(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM app_messages WHERE thread_id = $1",
                &[&thread_id],
            )
            .await
            .map_err(pg_err)?
            .get(0);

        let msg_id = Uuid::now_v7().to_string();
        tx.execute(
            "INSERT INTO app_messages(id, thread_id, seq, role, content, meta_json, created_at)
             VALUES ($1, $2, $3, $4, $5, $6, $7)",
            &[&msg_id, &thread_id, &next_seq, &r_clean, &content, &meta_json, &now],
        )
        .await
        .map_err(pg_err)?;

        tx.execute(
            "UPDATE app_threads SET updated_at = $1 WHERE id = $2",
            &[&now, &thread_id],
        )
        .await
        .map_err(pg_err)?;

        tx.commit().await.map_err(pg_err)?;

        Ok(AppMessage {
            id: msg_id,
            thread_id,
            thread_key: tk.to_string(),
            seq: next_seq,
            role: r_clean.to_string(),
            content: content.to_string(),
            meta_json,
            created_at: now,
        })
    }

    async fn patch_message_meta(
        &self,
        namespace: &str,
        message_id: &str,
        merge_patch: Value,
    ) -> Result<Option<AppMessage>> {
        ensure_json_object(&merge_patch, "merge_patch")?;
        let mut client = self.client().await?;
        let tx = client.transaction().await.map_err(pg_err)?;
        let row = tx
            .query_opt(
                "SELECT m.id, m.thread_id, t.thread_key, m.seq, m.role, m.content, m.meta_json, m.created_at
                 FROM app_messages m
                 JOIN app_threads t ON t.id = m.thread_id
                 WHERE m.id = $1 AND t.namespace = $2
                 FOR UPDATE OF m",
                &[&message_id, &namespace],
            )
            .await
            .map_err(pg_err)?;
        let Some(r) = row else {
            return Ok(None);
        };
        let mut meta: Value = r.get(6);
        rfc7396_merge_patch(&mut meta, merge_patch);
        let thread_id: String = r.get(1);
        let now = now_utc_iso();
        tx.execute(
            "UPDATE app_messages SET meta_json = $1 WHERE id = $2",
            &[&meta, &message_id],
        )
        .await
        .map_err(pg_err)?;
        tx.execute(
            "UPDATE app_threads SET updated_at = $1 WHERE id = $2",
            &[&now, &thread_id],
        )
        .await
        .map_err(pg_err)?;
        tx.commit().await.map_err(pg_err)?;

        Ok(Some(AppMessage {
            id: r.get(0),
            thread_id,
            thread_key: r.get(2),
            seq: r.get(3),
            role: r.get(4),
            content: r.get(5),
            meta_json: meta,
            created_at: r.get(7),
        }))
    }

    async fn list_messages(
        &self,
        namespace: &str,
        thread_key: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<AppMessage>> {
        let client = self.client().await?;
        let tk = thread_key.trim();
        let lim = limit.clamp(1, 5_000) as i64;
        let off = offset as i64;
        let rows = client
            .query(
                "SELECT m.id, m.thread_id, t.thread_key, m.seq, m.role, m.content, m.meta_json, m.created_at
                 FROM app_messages m
                 JOIN app_threads t ON t.id = m.thread_id
                 WHERE t.namespace = $1 AND t.thread_key = $2
                 ORDER BY m.seq ASC
                 LIMIT $3 OFFSET $4",
                &[&namespace, &tk, &lim, &off],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .into_iter()
            .map(|r| AppMessage {
                id: r.get(0),
                thread_id: r.get(1),
                thread_key: r.get(2),
                seq: r.get(3),
                role: r.get(4),
                content: r.get(5),
                meta_json: r.get(6),
                created_at: r.get(7),
            })
            .collect())
    }

    async fn clear_thread(&self, namespace: &str, thread_key: &str) -> Result<usize> {
        let client = self.client().await?;
        let tk = thread_key.trim();
        let n = client
            .execute(
                "DELETE FROM app_messages m
                 USING app_threads t
                 WHERE m.thread_id = t.id AND t.namespace = $1 AND t.thread_key = $2",
                &[&namespace, &tk],
            )
            .await
            .map_err(pg_err)?;
        let now = now_utc_iso();
        let _ = client
            .execute(
                "UPDATE app_threads SET updated_at = $1 WHERE namespace = $2 AND thread_key = $3",
                &[&now, &namespace, &tk],
            )
            .await;
        Ok(n as usize)
    }

    async fn list_threads(&self, namespace: &str) -> Result<Vec<AppThread>> {
        let client = self.client().await?;
        let rows = client
            .query(
                "SELECT t.id, t.namespace, t.thread_key, t.title, t.meta_json,
                        (SELECT COUNT(*) FROM app_messages m WHERE m.thread_id = t.id),
                        t.created_at, t.updated_at
                 FROM app_threads t
                 WHERE t.namespace = $1
                 ORDER BY t.updated_at DESC, t.thread_key ASC",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows
            .into_iter()
            .map(|r| AppThread {
                id: r.get(0),
                namespace: r.get(1),
                thread_key: r.get(2),
                title: r.get(3),
                meta_json: r.get(4),
                message_count: r.get::<_, i64>(5).max(0) as usize,
                created_at: r.get(6),
                updated_at: r.get(7),
            })
            .collect())
    }

    // ── 2.3 AuditStore ───────────────────────────────────────────────────────

    async fn record_audit_event(
        &self,
        namespace: &str,
        event: NewAuditEvent,
    ) -> Result<AuditEvent> {
        ensure_json_object(&event.meta_json, "meta_json")?;
        let id = Uuid::now_v7().to_string();
        let now = now_utc_iso();
        let target_ids_val = serde_json::to_value(&event.target_ids).unwrap_or_else(|_| Value::Array(vec![]));
        let before_val = serde_json::to_value(&event.before).unwrap_or_else(|_| Value::Object(Default::default()));
        let after_val = serde_json::to_value(&event.after).unwrap_or_else(|_| Value::Object(Default::default()));
        let undoable_i: i32 = if event.undoable { 1 } else { 0 };

        let mut client = self.client().await?;
        let tx = client.transaction().await.map_err(pg_err)?;

        if event.origin != "undo" && event.origin != "redo" {
            tx.execute(
                "UPDATE app_audit_events
                 SET redo_invalidated = 1
                 WHERE namespace = $1 AND undone_at IS NOT NULL AND redo_invalidated = 0",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        }

        let seq: i64 = tx
            .query_one(
                "INSERT INTO app_audit_events(
                    id, namespace, scope, actor, origin, action, summary,
                    target_ids_json, meta_json, before_json, after_json,
                    undoable, linked_event_id, created_at
                 )
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
                 RETURNING seq",
                &[
                    &id,
                    &namespace,
                    &event.scope,
                    &event.actor,
                    &event.origin,
                    &event.action,
                    &event.summary,
                    &target_ids_val,
                    &event.meta_json,
                    &before_val,
                    &after_val,
                    &undoable_i,
                    &event.linked_event_id,
                    &now,
                ],
            )
            .await
            .map_err(pg_err)?
            .get(0);

        tx.commit().await.map_err(pg_err)?;

        Ok(AuditEvent {
            seq,
            id,
            namespace: namespace.to_string(),
            scope: event.scope,
            actor: event.actor,
            origin: event.origin,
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

    async fn list_audit_events(
        &self,
        namespace: &str,
        filter: &AuditFilter,
    ) -> Result<Vec<AuditEvent>> {
        let client = self.client().await?;
        let lim = filter.limit.clamp(1, 5_000) as i64;
        let off = filter.offset as i64;
        let scope = filter.scope.as_deref();
        let origin = filter.origin.as_deref();
        let rows = client
            .query(
                &format!(
                    "SELECT {AUDIT_COLS}
                     FROM app_audit_events
                     WHERE namespace = $1
                       AND ($2::text IS NULL OR scope = $2)
                       AND ($3::text IS NULL OR origin = $3)
                     ORDER BY seq DESC
                     LIMIT $4 OFFSET $5"
                ),
                &[&namespace, &scope, &origin, &lim, &off],
            )
            .await
            .map_err(pg_err)?;
        Ok(rows.iter().map(audit_event_from_row).collect())
    }

    async fn audit_summary(&self, namespace: &str) -> Result<AuditSummary> {
        let client = self.client().await?;
        let total: i64 = client
            .query_one(
                "SELECT COUNT(*) FROM app_audit_events WHERE namespace = $1",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?
            .get(0);
        let next_u = client
            .query_opt(
                "SELECT summary, scope FROM app_audit_events
                 WHERE namespace = $1 AND undoable = 1 AND undone_at IS NULL
                 ORDER BY seq DESC LIMIT 1",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        let next_r = client
            .query_opt(
                "SELECT summary, scope FROM app_audit_events
                 WHERE namespace = $1 AND undoable = 1 AND undone_at IS NOT NULL AND redo_invalidated = 0
                 ORDER BY seq ASC LIMIT 1",
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;

        Ok(AuditSummary {
            total_events: total.max(0) as usize,
            can_undo: next_u.is_some(),
            undo_summary: next_u.as_ref().map(|r| r.get(0)),
            undo_scope: next_u.as_ref().map(|r| r.get(1)),
            can_redo: next_r.is_some(),
            redo_summary: next_r.as_ref().map(|r| r.get(0)),
            redo_scope: next_r.as_ref().map(|r| r.get(1)),
        })
    }

    async fn next_undoable_event(&self, namespace: &str) -> Result<Option<AuditEvent>> {
        let client = self.client().await?;
        let row = client
            .query_opt(
                &format!(
                    "SELECT {AUDIT_COLS}
                     FROM app_audit_events
                     WHERE namespace = $1 AND undoable = 1 AND undone_at IS NULL
                     ORDER BY seq DESC LIMIT 1"
                ),
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.as_ref().map(audit_event_from_row))
    }

    async fn next_redoable_event(&self, namespace: &str) -> Result<Option<AuditEvent>> {
        let client = self.client().await?;
        let row = client
            .query_opt(
                &format!(
                    "SELECT {AUDIT_COLS}
                     FROM app_audit_events
                     WHERE namespace = $1 AND undoable = 1 AND undone_at IS NOT NULL AND redo_invalidated = 0
                     ORDER BY seq ASC LIMIT 1"
                ),
                &[&namespace],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.as_ref().map(audit_event_from_row))
    }

    async fn mark_event_undone(
        &self,
        namespace: &str,
        event_id: &str,
        undone_at: &str,
    ) -> Result<bool> {
        let client = self.client().await?;
        let n = client
            .execute(
                "UPDATE app_audit_events SET undone_at = $1, redone_at = NULL
                 WHERE namespace = $2 AND id = $3",
                &[&undone_at, &namespace, &event_id],
            )
            .await
            .map_err(pg_err)?;
        Ok(n > 0)
    }

    async fn mark_event_redone(
        &self,
        namespace: &str,
        event_id: &str,
        redone_at: &str,
    ) -> Result<bool> {
        let client = self.client().await?;
        let n = client
            .execute(
                "UPDATE app_audit_events SET undone_at = NULL, redone_at = $1
                 WHERE namespace = $2 AND id = $3",
                &[&redone_at, &namespace, &event_id],
            )
            .await
            .map_err(pg_err)?;
        Ok(n > 0)
    }
}
