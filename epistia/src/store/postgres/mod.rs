//! Native async PostgreSQL + `pgvector` implementation of [`GraphStore`] and [`crate::AppStore`].
//!
//! Enabled via Cargo feature `postgres`. Uses `deadpool-postgres` + `tokio-postgres` + `pgvector`
//! with:
//! - Generated multilingual `'simple'` `tsvector` + GIN index (zero FTS triggers required)
//! - Native `JSONB` + GIN index for `node.props` and `app_*` payloads
//! - Lazy `node_vec(embedding vector(N))` + HNSW cosine index matching D17/D27 embedder identity
//! - Partial unique slug index (`WHERE slug IS NOT NULL AND deleted_at IS NULL`)
//! - PL/pgSQL integrity triggers enforcing the exact same invariants as `SqliteStore`

mod app;
mod edges;
mod meta;
mod nodes;
mod recall;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use deadpool_postgres::{Manager, ManagerConfig, Pool, RecyclingMethod};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio_postgres::NoTls;

use crate::error::{Error, Result};
use crate::graph::{Decay, ExpandOpts, PprOpts, PprResult, Subgraph};
use crate::judge::JudgeCaps;
use crate::model::{
    BatchOp, BatchReport, CommunityEdge, ContradictionDetail, Decision, DecisionRecord,
    DecisionSummary, Edge, EdgeEvidenceInput, EdgeEvidenceRow, EdgeHistoryRow, EdgeRow, EdgeStatus,
    EdgeUsage, EntityConnectivity, ExistingEdgeMatch, GlobalUsageSummary, Hit, LayerImportReport,
    LayerInfo, LayerMeta, LayerSnapshot, NamespaceStats, Node, NodeFilter, NodeMention,
    NodeSummary, NodeUpdate, NodeUsage, NodeVersion, RecallOpts, RelationAliasRow, RelationCount,
    RelationInverseRow, RelationTag, ResolvedEdgeRow, RestoreOutcome, SharedTargetGroup,
    SourceSpan, TaggedRelationMember,
};

use super::GraphStore;

const SCHEMA_SQL: &str = include_str!("schema.sql");

#[derive(Default)]
pub(crate) struct UsageBuffer {
    pub(crate) nodes: HashMap<String, [i64; 4]>,
    pub(crate) edges: HashMap<String, [i64; 2]>,
}

/// Async PostgreSQL + `pgvector` store implementing both [`GraphStore`] and [`crate::AppStore`].
#[derive(Clone)]
pub struct PostgresStore {
    pub(crate) pool: Pool,
    pub(crate) usage: Arc<Mutex<UsageBuffer>>,
}

impl PostgresStore {
    /// Connect to a PostgreSQL database (`postgres://user:pass@host:5432/db`)
    /// and apply the idempotent Schema v9 DDL (including `CREATE EXTENSION IF NOT EXISTS vector`).
    pub async fn connect(dsn: &str) -> Result<Self> {
        Self::connect_with_pool_size(dsn, 16).await
    }

    pub async fn connect_with_pool_size(dsn: &str, max_size: usize) -> Result<Self> {
        let pg_cfg: tokio_postgres::Config = dsn
            .parse()
            .map_err(|e| Error::Postgres(format!("invalid postgres DSN: {e}")))?;
        let mgr_cfg = ManagerConfig {
            recycling_method: RecyclingMethod::Fast,
        };
        let mgr = Manager::from_config(pg_cfg, NoTls, mgr_cfg);
        let pool = Pool::builder(mgr)
            .max_size(max_size.max(2))
            .build()
            .map_err(|e| Error::Postgres(format!("pool build failed: {e}")))?;

        let store = Self {
            pool,
            usage: Arc::new(Mutex::new(UsageBuffer::default())),
        };
        store.ensure_schema().await?;
        Ok(store)
    }

    pub(crate) async fn client(&self) -> Result<deadpool_postgres::Object> {
        self.pool
            .get()
            .await
            .map_err(|e| Error::Postgres(format!("pool checkout: {e}")))
    }

    async fn ensure_schema(&self) -> Result<()> {
        let client = self.client().await?;
        // Upgrade-safe v10 pre-steps on existing v9 databases before running `SCHEMA_SQL`:
        // `CREATE TABLE IF NOT EXISTS` does not add new columns, and `CREATE OR REPLACE VIEW`
        // rejects altered column lists without dropping the views first.
        let has_edge_table: bool = client
            .query_one(
                "SELECT EXISTS (
                    SELECT 1 FROM information_schema.tables
                    WHERE table_schema = current_schema() AND table_name = 'edge'
                 )",
                &[],
            )
            .await
            .map_err(pg_err)?
            .get(0);
        if has_edge_table {
            client
                .batch_execute(
                    "ALTER TABLE node ADD COLUMN IF NOT EXISTS valid_from TEXT;
                     ALTER TABLE node ADD COLUMN IF NOT EXISTS valid_until TEXT;
                     ALTER TABLE edge ADD COLUMN IF NOT EXISTS props JSONB;
                     ALTER TABLE edge ADD COLUMN IF NOT EXISTS judged_at TEXT;
                     ALTER TABLE edge ADD COLUMN IF NOT EXISTS superseded_at TEXT;
                     DROP VIEW IF EXISTS edge_traversable;
                     DROP VIEW IF EXISTS edge_resolved;",
                )
                .await
                .map_err(|e| Error::Postgres(format!("v10 pre-migration failed: {e}")))?;
        }
        client
            .batch_execute(SCHEMA_SQL)
            .await
            .map_err(|e| Error::Postgres(format!("schema migration failed: {e}")))?;
        // Idempotent v10 backfills: explicit `tentative`, `superseded_at`, and `judged_at`.
        client
            .batch_execute(
                "UPDATE edge SET status = 'tentative'
                 WHERE status = 'proposed' AND judge_p IS NOT NULL;
                 UPDATE edge
                 SET superseded_at = COALESCE(
                   CASE WHEN evidence IS NOT NULL AND evidence LIKE '{%' THEN (evidence::jsonb #>> '{superseded,at}') END,
                   created_at
                 )
                 WHERE status = 'superseded' AND superseded_at IS NULL;
                 UPDATE edge
                 SET judged_at = COALESCE(
                   (SELECT MAX(ee.judged_at) FROM edge_evidence ee WHERE ee.edge_id = edge.id AND ee.judged_at IS NOT NULL),
                   created_at
                 )
                 WHERE judge_p IS NOT NULL AND judged_at IS NULL;",
            )
            .await
            .map_err(pg_err)?;
        client
            .execute(
                "INSERT INTO meta(key, value) VALUES ('schema_version', '10')
                 ON CONFLICT(key) DO UPDATE SET value = '10'",
                &[],
            )
            .await
            .map_err(pg_err)?;
        Ok(())
    }

    /// Lazily create `node_vec` once embedding dimension is known (matching D17/D27).
    pub(crate) async fn ensure_node_vec(&self, dim: usize) -> Result<()> {
        if dim == 0 || dim > 16_000 {
            return Err(Error::Schema(format!("invalid embedding dimension {dim}")));
        }
        let client = self.client().await?;
        let ddl = format!(
            "CREATE TABLE IF NOT EXISTS node_vec (
                node_id   TEXT PRIMARY KEY REFERENCES node(id) ON DELETE CASCADE,
                namespace TEXT NOT NULL,
                kind      TEXT NOT NULL,
                embedding vector({dim}) NOT NULL
             );
             CREATE INDEX IF NOT EXISTS node_vec_ns_kind ON node_vec(namespace, kind);"
        );
        client
            .batch_execute(&ddl)
            .await
            .map_err(|e| Error::Postgres(format!("create node_vec({dim}) failed: {e}")))?;
        if dim <= 2000 {
            let _ = client
                .batch_execute(
                    "CREATE INDEX IF NOT EXISTS node_vec_hnsw
                     ON node_vec USING hnsw (embedding vector_cosine_ops);",
                )
                .await;
        }
        Ok(())
    }

    pub(crate) async fn has_node_vec_table(&self) -> bool {
        let Ok(client) = self.client().await else {
            return false;
        };
        client
            .query_one(
                "SELECT EXISTS (
                    SELECT 1 FROM information_schema.tables
                    WHERE table_schema = current_schema() AND table_name = 'node_vec'
                 )",
                &[],
            )
            .await
            .map(|r| r.get::<_, bool>(0))
            .unwrap_or(false)
    }
}

pub(crate) fn pg_err(e: tokio_postgres::Error) -> Error {
    if let Some(db) = e.as_db_error() {
        let mut msg = format!("{}: {}", db.code().code(), db.message());
        if let Some(detail) = db.detail() {
            msg.push_str(&format!(" ({detail})"));
        }
        if let Some(constraint) = db.constraint() {
            msg.push_str(&format!(" [constraint: {constraint}]"));
        }
        Error::Postgres(msg)
    } else {
        Error::Postgres(e.to_string())
    }
}

pub(crate) fn normalize_label(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

pub(crate) fn sha256_hex(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    format!("{:x}", h.finalize())
}

pub(crate) fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

pub(crate) fn rfc7396_merge_patch(target: &mut Value, patch: Value) {
    match patch {
        Value::Object(patch_map) => {
            if !target.is_object() {
                *target = Value::Object(serde_json::Map::new());
            }
            let target_map = target.as_object_mut().expect("object");
            for (k, v) in patch_map {
                if v.is_null() {
                    target_map.remove(&k);
                } else {
                    let entry = target_map.entry(k).or_insert(Value::Null);
                    rfc7396_merge_patch(entry, v);
                }
            }
        }
        other => *target = other,
    }
}

pub(crate) fn node_from_row(r: &tokio_postgres::Row) -> Node {
    Node {
        id: Some(r.get(0)),
        kind: r.get(1),
        label: r.get(2),
        slug: r.get(3),
        body: r.get(4),
        confidence: r.get(5),
        source_id: r.get(6),
        layer: r.get(7),
        props: r.get(8),
        deleted_at: r.get(9),
        valid_from: r.get(10),
        valid_until: r.get(11),
    }
}

pub(crate) fn edge_from_row(r: &tokio_postgres::Row) -> EdgeRow {
    EdgeRow {
        id: r.get(0),
        src: r.get(1),
        dst: r.get(2),
        rel_id: r.get(3),
        weight: r.get(4),
        judge_p: r.get(5),
        status: r.get(6),
        evidence: r.get(7),
        valid_from: r.get(8),
        valid_until: r.get(9),
        layer: r.get(10),
        props: r.get(11),
    }
}

pub(crate) fn resolved_edge_from_row(r: &tokio_postgres::Row) -> ResolvedEdgeRow {
    ResolvedEdgeRow {
        id: r.get(0),
        src: r.get(1),
        dst: r.get(2),
        src_label: r.get(3),
        src_kind: r.get(4),
        src_body: r.get(5),
        dst_label: r.get(6),
        dst_kind: r.get(7),
        dst_body: r.get(8),
        rel_id: r.get(9),
        rel_label: r.get(10),
        rel_body: r.get(11),
        weight: r.get(12),
        judge_p: r.get(13),
        status: r.get(14),
        created_at: r.get(15),
        evidence: r.get(16),
        valid_from: r.get(17),
        valid_until: r.get(18),
        layer: r.get(19),
        props: r.get(20),
    }
}

pub(crate) fn parse_age_days(created_at: &str) -> f64 {
    // Parse YYYY-MM-DD prefix for approximate age in days (matches SQLite julianday delta)
    fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
        let y = y - if m <= 2 { 1 } else { 0 };
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = y - era * 400;
        let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        era * 146_097 + doe - 719_468
    }
    let parse_d = |s: &str| -> Option<f64> {
        let b = s.as_bytes();
        if b.len() < 10 {
            return None;
        }
        let y: i64 = s.get(0..4)?.parse().ok()?;
        let m: i64 = s.get(5..7)?.parse().ok()?;
        let d: i64 = s.get(8..10)?.parse().ok()?;
        let mut frac = 0.0;
        if b.len() >= 19 {
            if let (Ok(hh), Ok(mm), Ok(ss)) = (
                s[11..13].parse::<f64>(),
                s[14..16].parse::<f64>(),
                s[17..19].parse::<f64>(),
            ) {
                frac = (hh * 3600.0 + mm * 60.0 + ss) / 86_400.0;
            }
        }
        Some(days_from_civil(y, m, d) as f64 + frac)
    };
    let now = crate::temporal::now_utc_iso();
    match (parse_d(&now), parse_d(created_at)) {
        (Some(a), Some(b)) => (a - b).max(0.0),
        _ => 0.0,
    }
}

#[async_trait]
impl GraphStore for PostgresStore {
    async fn add_node(&self, namespace: &str, node: Node) -> Result<String> {
        self.pg_add_node(namespace, node).await
    }

    async fn add_nodes_with_vectors(
        &self,
        namespace: &str,
        items: Vec<(Node, Option<Vec<f32>>)>,
    ) -> Result<Vec<String>> {
        self.pg_add_nodes_with_vectors(namespace, items).await
    }

    async fn get_node(&self, namespace: &str, id: &str) -> Result<Option<Node>> {
        self.pg_get_node(namespace, id).await
    }

    async fn get_node_by_slug(&self, namespace: &str, slug: &str) -> Result<Option<Node>> {
        self.pg_get_node_by_slug(namespace, slug).await
    }

    async fn get_node_at(
        &self,
        namespace: &str,
        id: &str,
        as_of: Option<&str>,
        known_at: Option<&str>,
    ) -> Result<Option<Node>> {
        self.pg_get_node_at(namespace, id, as_of, known_at).await
    }

    async fn node_history(&self, namespace: &str, id: &str) -> Result<Vec<NodeVersion>> {
        self.pg_node_history(namespace, id).await
    }

    async fn edge_history(&self, namespace: &str, edge_id: &str) -> Result<Vec<EdgeHistoryRow>> {
        self.pg_edge_history(namespace, edge_id).await
    }

    async fn node_exists(&self, namespace: &str, id: &str) -> Result<bool> {
        self.pg_node_exists(namespace, id).await
    }

    async fn nodes_by_ids(&self, namespace: &str, ids: &[String]) -> Result<Vec<Node>> {
        self.pg_nodes_by_ids(namespace, ids).await
    }

    async fn update_node(&self, namespace: &str, id: &str, u: &NodeUpdate) -> Result<bool> {
        self.pg_update_node_with_vector(namespace, id, u, None).await
    }

    async fn update_node_with_vector(
        &self,
        namespace: &str,
        id: &str,
        u: &NodeUpdate,
        embedding: Option<&[f32]>,
    ) -> Result<bool> {
        self.pg_update_node_with_vector(namespace, id, u, embedding)
            .await
    }

    async fn delete_node(&self, namespace: &str, id: &str) -> Result<()> {
        self.pg_delete_node(namespace, id).await
    }

    async fn soft_delete_node(&self, namespace: &str, id: &str) -> Result<bool> {
        self.pg_soft_delete_node(namespace, id).await
    }

    async fn restore_node(&self, namespace: &str, id: &str) -> Result<RestoreOutcome> {
        self.pg_restore_node(namespace, id).await
    }

    async fn apply_batch(&self, namespace: &str, ops: Vec<BatchOp>) -> Result<BatchReport> {
        self.pg_apply_batch(namespace, ops).await
    }

    async fn alias_node(
        &self,
        namespace: &str,
        alias_id: &str,
        canonical_id: &str,
        source_id: Option<&str>,
        judge_p: Option<f64>,
        decision_id: Option<&str>,
    ) -> Result<()> {
        self.pg_alias_node(namespace, alias_id, canonical_id, source_id, judge_p, decision_id)
            .await
    }

    async fn unalias_node(&self, namespace: &str, alias_id: &str) -> Result<bool> {
        self.pg_unalias_node(namespace, alias_id).await
    }

    async fn list_node_aliases(
        &self,
        namespace: &str,
        canonical_id: Option<&str>,
    ) -> Result<Vec<crate::model::NodeAliasRow>> {
        self.pg_list_node_aliases(namespace, canonical_id).await
    }

    async fn resolve_canonical_node_id(&self, namespace: &str, id: &str) -> Result<String> {
        self.pg_resolve_canonical_node_id(namespace, id).await
    }

    async fn edges_for_nodes_raw(
        &self,
        namespace: &str,
        node_ids: &[String],
        extra_edge_ids: &[String],
    ) -> Result<Vec<EdgeRow>> {
        self.pg_edges_for_nodes_raw(namespace, node_ids, extra_edge_ids)
            .await
    }

    async fn upsert_vector(&self, namespace: &str, id: &str, embedding: &[f32]) -> Result<()> {
        self.pg_upsert_vector(namespace, id, embedding).await
    }

    async fn set_embedder(&self, model: &str, dim: usize) -> Result<()> {
        self.pg_set_embedder(model, dim).await
    }

    async fn node_vec_exists(&self) -> bool {
        self.has_node_vec_table().await
    }

    async fn find_relation_node(
        &self,
        namespace: &str,
        label: &str,
        body: Option<&str>,
    ) -> Result<Option<String>> {
        self.pg_find_relation_node(namespace, label, body).await
    }

    async fn find_content_node_by_label(
        &self,
        namespace: &str,
        label: &str,
        preferred_kind: Option<&str>,
    ) -> Result<Option<String>> {
        self.pg_find_content_node_by_label(namespace, label, preferred_kind)
            .await
    }

    async fn find_relation_by_label(&self, namespace: &str, label: &str) -> Result<Option<String>> {
        self.pg_find_relation_by_label(namespace, label).await
    }

    async fn find_relation_body_by_label(
        &self,
        namespace: &str,
        rel_label: &str,
    ) -> Result<Option<String>> {
        self.pg_find_relation_body_by_label(namespace, rel_label)
            .await
    }

    async fn find_similar_relation_same_label(
        &self,
        namespace: &str,
        rel_label: &str,
        query_vec: &[f32],
        min_cosine: f32,
    ) -> Result<Option<(String, f32)>> {
        self.pg_find_similar_relation_same_label(namespace, rel_label, query_vec, min_cosine)
            .await
    }

    async fn relation_nodes(&self, namespace: &str) -> Result<Vec<Node>> {
        self.pg_relation_nodes(namespace).await
    }

    async fn content_nodes_summary(&self, namespace: &str) -> Result<Vec<NodeSummary>> {
        self.pg_content_nodes_summary(namespace).await
    }

    async fn list_nodes_by_kind(
        &self,
        namespace: &str,
        kind: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Node>> {
        self.pg_list_nodes_by_kind(namespace, kind, limit).await
    }

    async fn list_nodes_in_layer(
        &self,
        namespace: &str,
        layer: &str,
        kind: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Node>> {
        self.pg_list_nodes_in_layer(namespace, layer, kind, limit)
            .await
    }

    async fn query_nodes(&self, namespace: &str, filter: &NodeFilter) -> Result<Vec<Node>> {
        self.pg_query_nodes(namespace, filter).await
    }

    async fn count_nodes(&self, namespace: &str, filter: &NodeFilter) -> Result<usize> {
        self.pg_count_nodes(namespace, filter).await
    }

    async fn community_graph_edges(
        &self,
        namespace: &str,
        layers: Option<&[String]>,
        include_tentative: bool,
    ) -> Result<Vec<CommunityEdge>> {
        self.pg_community_graph_edges(namespace, layers, include_tentative)
            .await
    }

    async fn nodes_by_kind_all_namespaces(
        &self,
        kind: &str,
    ) -> Result<Vec<(String, String, String)>> {
        self.pg_nodes_by_kind_all_namespaces(kind).await
    }

    async fn nearest_content_nodes(
        &self,
        namespace: &str,
        query_vec: &[f32],
        limit: usize,
        min_cosine: f32,
    ) -> Result<Vec<(String, String, String, f32)>> {
        self.pg_nearest_content_nodes(namespace, query_vec, limit, min_cosine)
            .await
    }

    async fn topic_nodes_with_optional_vectors(
        &self,
        namespace: &str,
    ) -> Result<Vec<(String, String, String, Option<Vec<f32>>)>> {
        self.pg_topic_nodes_with_optional_vectors(namespace).await
    }

    // -- sources & mentions ---------------------------------------------------

    async fn add_source(&self, uri: &str, mime: Option<&str>, payload: &str) -> Result<String> {
        self.pg_add_source(uri, mime, payload).await
    }

    async fn find_source_in_namespace(
        &self,
        namespace: &str,
        payload: &str,
    ) -> Result<Option<String>> {
        self.pg_find_source_in_namespace(namespace, payload).await
    }

    async fn find_latest_source_by_uri(
        &self,
        namespace: &str,
        uri: &str,
    ) -> Result<Option<(String, String, String)>> {
        self.pg_find_latest_source_by_uri(namespace, uri).await
    }

    async fn migrate_unchanged_source_evidence(
        &self,
        namespace: &str,
        old_source_id: &str,
        new_source_id: &str,
        layer: &str,
        unchanged_sections: &[String],
    ) -> Result<usize> {
        self.pg_migrate_unchanged_source_evidence(
            namespace,
            old_source_id,
            new_source_id,
            layer,
            unchanged_sections,
        )
        .await
    }

    async fn invalidate_source_evidence(
        &self,
        namespace: &str,
        old_source_id: &str,
        layer: &str,
        sections: Option<&[String]>,
        effective_at: &str,
        new_source_id: &str,
        alpha: f32,
        margin: f32,
    ) -> Result<(usize, usize, usize)> {
        self.pg_invalidate_source_evidence(
            namespace,
            old_source_id,
            layer,
            sections,
            effective_at,
            new_source_id,
            alpha,
            margin,
        )
        .await
    }

    async fn add_mention(
        &self,
        node_id: &str,
        source_id: &str,
        char_start: i64,
        char_end: i64,
    ) -> Result<String> {
        self.pg_add_mention(node_id, source_id, char_start, char_end)
            .await
    }

    async fn source_spans_for_nodes(
        &self,
        namespace: &str,
        node_ids: &[String],
        margin_chars: usize,
    ) -> Result<Vec<SourceSpan>> {
        self.pg_source_spans_for_nodes(namespace, node_ids, margin_chars)
            .await
    }

    async fn mentions_for_nodes(
        &self,
        ids: &[String],
    ) -> Result<HashMap<String, Vec<NodeMention>>> {
        self.pg_mentions_for_nodes(ids).await
    }

    async fn sources_by_ids(
        &self,
        source_ids: &[String],
    ) -> Result<HashMap<String, (String, String)>> {
        self.pg_sources_by_ids(source_ids).await
    }

    // -- edges, lifecycle & contradictions ------------------------------------

    async fn add_edge(&self, namespace: &str, edge: Edge) -> Result<String> {
        self.pg_add_edge(namespace, edge).await
    }

    async fn get_edge(&self, namespace: &str, id: &str) -> Result<Option<EdgeRow>> {
        self.pg_get_edge(namespace, id).await
    }

    async fn update_edge(&self, namespace: &str, id: &str, u: &crate::model::EdgeUpdate) -> Result<bool> {
        self.pg_update_edge(namespace, id, u).await
    }

    async fn query_edges(
        &self,
        namespace: &str,
        filter: &crate::model::EdgeFilter,
    ) -> Result<Vec<ResolvedEdgeRow>> {
        self.pg_query_edges(namespace, filter).await
    }

    async fn has_active_edge(
        &self,
        namespace: &str,
        src: &str,
        rel_label: &str,
        dst: &str,
    ) -> Result<bool> {
        self.pg_has_active_edge(namespace, src, rel_label, dst)
            .await
    }

    async fn find_edge_by_endpoints_and_rel(
        &self,
        namespace: &str,
        src: &str,
        rel_label: &str,
        dst: &str,
    ) -> Result<Option<ExistingEdgeMatch>> {
        self.pg_find_edge_by_endpoints_and_rel(namespace, src, rel_label, dst)
            .await
    }

    async fn upsert_edge_evidence(
        &self,
        namespace: &str,
        ev: EdgeEvidenceInput,
    ) -> Result<bool> {
        self.pg_upsert_edge_evidence(namespace, ev).await
    }

    async fn edge_evidence_for_edges(
        &self,
        namespace: &str,
        edge_ids: &[String],
    ) -> Result<HashMap<String, Vec<EdgeEvidenceRow>>> {
        self.pg_edge_evidence_for_edges(namespace, edge_ids).await
    }

    async fn edge_source_counts(
        &self,
        namespace: &str,
        edge_ids: &[String],
    ) -> Result<HashMap<String, usize>> {
        self.pg_edge_source_counts(namespace, edge_ids).await
    }

    async fn record_edge_evidence_judgement(
        &self,
        namespace: &str,
        edge_id: &str,
        source_id: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<()> {
        self.pg_record_edge_evidence_judgement(namespace, edge_id, source_id, judge_p, decision_id)
            .await
    }

    async fn recompute_edge_corroboration(
        &self,
        namespace: &str,
        edge_id: &str,
        alpha: f32,
        margin: f32,
    ) -> Result<Option<(f32, EdgeStatus)>> {
        self.pg_recompute_edge_corroboration(namespace, edge_id, alpha, margin)
            .await
    }

    // -- overlay layers -------------------------------------------------------

    async fn upsert_layer(&self, namespace: &str, meta: LayerMeta) -> Result<()> {
        self.pg_upsert_layer(namespace, meta).await
    }

    async fn list_layers(&self, namespace: &str) -> Result<Vec<LayerInfo>> {
        self.pg_list_layers(namespace).await
    }

    async fn delete_layer(&self, namespace: &str, layer: &str) -> Result<(usize, usize)> {
        self.pg_delete_layer(namespace, layer).await
    }

    async fn layer_is_readonly(&self, namespace: &str, layer: &str) -> Result<bool> {
        self.pg_layer_is_readonly(namespace, layer).await
    }

    async fn export_layer_snapshot(
        &self,
        namespace: &str,
        layers: Option<&[String]>,
    ) -> Result<LayerSnapshot> {
        self.pg_export_layer_snapshot(namespace, layers).await
    }

    async fn apply_layer_snapshot(
        &self,
        namespace: &str,
        target_layer: &str,
        snapshot: LayerSnapshot,
        readonly: bool,
        source_ref: Option<&str>,
    ) -> Result<LayerImportReport> {
        self.pg_apply_layer_snapshot(namespace, target_layer, snapshot, readonly, source_ref)
            .await
    }

    async fn proposed_edges(&self, namespace: &str) -> Result<Vec<EdgeRow>> {
        self.pg_proposed_edges(namespace).await
    }

    async fn edges_between(&self, namespace: &str, src: &str, dst: &str) -> Result<Vec<EdgeRow>> {
        self.pg_edges_between(namespace, src, dst).await
    }

    async fn resolved_edges(
        &self,
        namespace: &str,
        statuses: &[EdgeStatus],
        as_of: Option<&str>,
    ) -> Result<Vec<ResolvedEdgeRow>> {
        self.pg_resolved_edges(namespace, statuses, as_of).await
    }

    async fn resolved_edges_for_node(
        &self,
        namespace: &str,
        node_id: &str,
    ) -> Result<Vec<ResolvedEdgeRow>> {
        self.pg_resolved_edges_for_node(namespace, node_id).await
    }

    async fn resolved_edges_by_ids(&self, edge_ids: &[String]) -> Result<Vec<ResolvedEdgeRow>> {
        self.pg_resolved_edges_by_ids(edge_ids).await
    }

    async fn edge_endpoints_for_relations(&self, rel_ids: &[String]) -> Result<Vec<(String, String)>> {
        self.pg_edge_endpoints_for_relations(rel_ids).await
    }

    async fn set_edge_judgement(
        &self,
        namespace: &str,
        id: &str,
        judge_p: f32,
        status: &str,
    ) -> Result<()> {
        self.pg_set_edge_judgement(namespace, id, judge_p, status)
            .await
    }

    async fn set_edge_status(&self, namespace: &str, id: &str, status: &str) -> Result<bool> {
        self.pg_set_edge_status(namespace, id, status).await
    }

    async fn review_edge(
        &self,
        namespace: &str,
        id: &str,
        status: EdgeStatus,
        reason: Option<&str>,
    ) -> Result<bool> {
        self.pg_review_edge(namespace, id, status, reason).await
    }

    async fn supersede_edge(
        &self,
        namespace: &str,
        old_edge_id: &str,
        new_edge_id: &str,
        reason: Option<&str>,
    ) -> Result<()> {
        self.pg_supersede_edge(namespace, old_edge_id, new_edge_id, reason)
            .await
    }

    async fn add_contradiction(
        &self,
        edge_a: &str,
        edge_b: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<String> {
        self.pg_add_contradiction(edge_a, edge_b, judge_p, decision_id)
            .await
    }

    async fn resolve_contradiction(
        &self,
        namespace: &str,
        contradiction_id: &str,
        winner_edge_id: Option<&str>,
        loser_status: EdgeStatus,
        reason: Option<&str>,
    ) -> Result<(String, String)> {
        self.pg_resolve_contradiction(
            namespace,
            contradiction_id,
            winner_edge_id,
            loser_status,
            reason,
        )
        .await
    }

    async fn open_contradictions(&self, namespace: &str) -> Result<Vec<ContradictionDetail>> {
        self.pg_open_contradictions(namespace).await
    }

    async fn contradictions_for_edges(
        &self,
        edge_ids: &[String],
    ) -> Result<Vec<ContradictionDetail>> {
        self.pg_contradictions_for_edges(edge_ids).await
    }

    // -- search, expansion & PPR ----------------------------------------------

    async fn recall(
        &self,
        namespace: &str,
        query: &str,
        vec: Option<&[f32]>,
        opts: &RecallOpts,
    ) -> Result<Vec<Hit>> {
        self.pg_recall(namespace, query, vec, opts).await
    }

    async fn recall_text(
        &self,
        namespace: &str,
        query: &str,
        opts: &RecallOpts,
    ) -> Result<Vec<Hit>> {
        self.pg_recall_text(namespace, query, opts).await
    }

    async fn recall_vectorized(
        &self,
        namespace: &str,
        query: &str,
        query_vec: &[f32],
        opts: &RecallOpts,
    ) -> Result<Vec<Hit>> {
        self.pg_recall_vectorized(namespace, query, query_vec, opts)
            .await
    }

    async fn expand(
        &self,
        namespace: &str,
        opts: &ExpandOpts,
        decay: &Decay,
    ) -> Result<Subgraph> {
        self.pg_expand(namespace, opts, decay).await
    }

    async fn ppr_rank(
        &self,
        namespace: &str,
        opts: &PprOpts,
        decay: &Decay,
    ) -> Result<PprResult> {
        self.pg_ppr_rank(namespace, opts, decay).await
    }

    // -- symbolic & tag-aware queries -----------------------------------------

    async fn shared_targets(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
    ) -> Result<Vec<SharedTargetGroup>> {
        self.pg_shared_targets_as_of(namespace, rel_label, None)
            .await
    }

    async fn shared_targets_as_of(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<Vec<SharedTargetGroup>> {
        self.pg_shared_targets_as_of(namespace, rel_label, as_of)
            .await
    }

    async fn relation_counts(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
    ) -> Result<Vec<RelationCount>> {
        self.pg_relation_counts_as_of(namespace, rel_label, None)
            .await
    }

    async fn relation_counts_as_of(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<Vec<RelationCount>> {
        self.pg_relation_counts_as_of(namespace, rel_label, as_of)
            .await
    }

    async fn find_exact_label_matches(
        &self,
        namespace: &str,
        text: &str,
        limit: usize,
    ) -> Result<Vec<(String, String)>> {
        self.pg_find_exact_label_matches(namespace, text, limit)
            .await
    }

    async fn entity_pair_connectivity(
        &self,
        namespace: &str,
        node_ids: &[String],
    ) -> Result<EntityConnectivity> {
        self.pg_entity_pair_connectivity(namespace, node_ids).await
    }

    async fn nodes_missing_relation(
        &self,
        namespace: &str,
        kind: Option<&str>,
        rel_label: &str,
        outgoing: bool,
    ) -> Result<Vec<Node>> {
        self.pg_nodes_missing_relation_as_of(namespace, kind, rel_label, outgoing, None)
            .await
    }

    async fn nodes_missing_relation_as_of(
        &self,
        namespace: &str,
        kind: Option<&str>,
        rel_label: &str,
        outgoing: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<Node>> {
        self.pg_nodes_missing_relation_as_of(namespace, kind, rel_label, outgoing, as_of)
            .await
    }

    async fn shared_targets_for_tag(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
    ) -> Result<Vec<SharedTargetGroup>> {
        self.pg_shared_targets_for_tag_as_of(namespace, label_id, label_name, query_flipped, None)
            .await
    }

    async fn shared_targets_for_tag_as_of(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<SharedTargetGroup>> {
        self.pg_shared_targets_for_tag_as_of(namespace, label_id, label_name, query_flipped, as_of)
            .await
    }

    async fn relation_counts_for_tag(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
    ) -> Result<(Option<RelationCount>, Vec<RelationCount>)> {
        self.pg_relation_counts_for_tag_as_of(namespace, label_id, label_name, query_flipped, None)
            .await
    }

    async fn relation_counts_for_tag_as_of(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<(Option<RelationCount>, Vec<RelationCount>)> {
        self.pg_relation_counts_for_tag_as_of(
            namespace,
            label_id,
            label_name,
            query_flipped,
            as_of,
        )
        .await
    }

    async fn nodes_missing_relation_for_tag(
        &self,
        namespace: &str,
        kind: Option<&str>,
        label_id: &str,
        outgoing: bool,
        query_flipped: bool,
    ) -> Result<Vec<Node>> {
        self.pg_nodes_missing_relation_for_tag_as_of(
            namespace,
            kind,
            label_id,
            outgoing,
            query_flipped,
            None,
        )
        .await
    }

    async fn nodes_missing_relation_for_tag_as_of(
        &self,
        namespace: &str,
        kind: Option<&str>,
        label_id: &str,
        outgoing: bool,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<Node>> {
        self.pg_nodes_missing_relation_for_tag_as_of(
            namespace,
            kind,
            label_id,
            outgoing,
            query_flipped,
            as_of,
        )
        .await
    }

    // -- relation tags, aliases, inverses & variants --------------------------

    async fn namespace_schema_summary(
        &self,
        namespace: &str,
    ) -> Result<(Vec<String>, Vec<String>)> {
        self.pg_namespace_schema_summary(namespace).await
    }

    async fn top_relation_labels(
        &self,
        namespace: &str,
        limit: usize,
    ) -> Result<Vec<(String, usize)>> {
        self.pg_top_relation_labels(namespace, limit).await
    }

    async fn list_relation_tags(&self, namespace: &str) -> Result<Vec<RelationTag>> {
        self.pg_list_relation_tags(namespace).await
    }

    async fn find_tag_by_label(
        &self,
        namespace: &str,
        label: &str,
    ) -> Result<Option<RelationTag>> {
        self.pg_find_tag_by_label(namespace, label).await
    }

    async fn upsert_label_meta(
        &self,
        namespace: &str,
        label_id: &str,
        directional: bool,
        threshold: f32,
        source: &str,
        last_checked_at: Option<&str>,
    ) -> Result<()> {
        self.pg_upsert_label_meta(
            namespace,
            label_id,
            directional,
            threshold,
            source,
            last_checked_at,
        )
        .await
    }

    async fn update_label_watermark(
        &self,
        namespace: &str,
        label_id: &str,
        last_checked_at: &str,
    ) -> Result<()> {
        self.pg_update_label_watermark(namespace, label_id, last_checked_at)
            .await
    }

    async fn upsert_node_label(
        &self,
        namespace: &str,
        node_id: &str,
        label_id: &str,
        orientation: &str,
        p: f32,
        source: &str,
        decision_id: Option<&str>,
    ) -> Result<()> {
        self.pg_upsert_node_label(
            namespace,
            node_id,
            label_id,
            orientation,
            p,
            source,
            decision_id,
        )
        .await
    }

    async fn tag_assignments_for_label(
        &self,
        namespace: &str,
        label_id: &str,
    ) -> Result<Vec<TaggedRelationMember>> {
        self.pg_tag_assignments_for_label(namespace, label_id).await
    }

    async fn relation_nodes_with_edges(
        &self,
        namespace: &str,
        after_created_at: Option<&str>,
    ) -> Result<Vec<(Node, String, usize)>> {
        self.pg_relation_nodes_with_edges(namespace, after_created_at)
            .await
    }

    async fn latest_relation_created_at(&self, namespace: &str) -> Result<Option<String>> {
        self.pg_latest_relation_created_at(namespace).await
    }

    async fn relation_vectors(
        &self,
        namespace: &str,
        only_untagged: bool,
    ) -> Result<Vec<(String, String, String, usize, Vec<f32>)>> {
        self.pg_relation_vectors(namespace, only_untagged).await
    }

    async fn embedded_relations(
        &self,
        namespace: Option<&str>,
    ) -> Result<Vec<(NodeSummary, Vec<f32>)>> {
        self.pg_embedded_relations(namespace).await
    }

    async fn existing_variant_alias_pairs(
        &self,
        namespace: &str,
    ) -> Result<HashSet<(String, String)>> {
        self.pg_existing_variant_alias_pairs(namespace).await
    }

    async fn inverse_ids(&self, namespace: &str, rel_id: &str) -> Result<Vec<String>> {
        self.pg_inverse_ids(namespace, rel_id).await
    }

    async fn relation_aliases(&self, namespace: &str) -> Result<Vec<RelationAliasRow>> {
        self.pg_relation_aliases(namespace).await
    }

    async fn relation_inverses(&self, namespace: &str) -> Result<Vec<RelationInverseRow>> {
        self.pg_relation_inverses(namespace).await
    }

    async fn all_relation_inverses(&self) -> Result<Vec<(String, String)>> {
        self.pg_all_relation_inverses().await
    }

    async fn aliased_relation_ids(&self, namespace: &str) -> Result<Vec<String>> {
        self.pg_aliased_relation_ids(namespace).await
    }

    async fn add_alias(
        &self,
        alias_id: &str,
        canonical_id: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<()> {
        self.pg_add_alias(alias_id, canonical_id, judge_p, decision_id)
            .await
    }

    async fn remove_alias(&self, namespace: &str, alias_id: &str) -> Result<bool> {
        self.pg_remove_alias(namespace, alias_id).await
    }

    async fn add_inverse(
        &self,
        rel_a: &str,
        rel_b: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<()> {
        self.pg_add_inverse(rel_a, rel_b, judge_p, decision_id)
            .await
    }

    // -- judge metadata & decision archive ------------------------------------

    async fn judge_caps(&self, model: &str) -> Result<Option<JudgeCaps>> {
        self.pg_judge_caps(model).await
    }

    async fn set_judge_caps(&self, model: &str, caps: &JudgeCaps) -> Result<()> {
        self.pg_set_judge_caps(model, caps).await
    }

    async fn clear_judge_caps(&self, model: &str) -> Result<()> {
        self.pg_clear_judge_caps(model).await
    }

    async fn log_decision(&self, d: &Decision) -> Result<()> {
        self.pg_log_decision(d).await
    }

    async fn decisions_list(
        &self,
        namespace: &str,
        qtype: Option<&str>,
        limit: usize,
    ) -> Result<Vec<DecisionSummary>> {
        self.pg_decisions_list(namespace, qtype, limit).await
    }

    async fn decisions_for_node(
        &self,
        namespace: &str,
        node_id: &str,
        limit: usize,
    ) -> Result<Vec<DecisionSummary>> {
        self.pg_decisions_for_node(namespace, node_id, limit).await
    }

    async fn get_decision(&self, id: &str) -> Result<Option<DecisionRecord>> {
        self.pg_get_decision(id).await
    }

    // -- usage & action memory ------------------------------------------------

    fn record_usage(&self, ids: &[String], channel: usize) {
        self.pg_record_usage(ids, channel);
    }

    fn record_edge_usage(&self, ids: &[String], channel: usize) {
        self.pg_record_edge_usage(ids, channel);
    }

    async fn flush_usage(&self) {
        self.pg_flush_usage().await;
    }

    async fn usage_for(&self, ids: &[String]) -> HashMap<String, (i64, f64)> {
        self.pg_usage_for(ids).await
    }

    async fn node_usage_stats(
        &self,
        namespace: &str,
        ids: &[String],
    ) -> HashMap<String, NodeUsage> {
        self.pg_node_usage_stats(namespace, ids).await
    }

    async fn edge_usage_stats(
        &self,
        namespace: &str,
        ids: &[String],
    ) -> HashMap<String, EdgeUsage> {
        self.pg_edge_usage_stats(namespace, ids).await
    }

    async fn record_action(&self, query_embedding: &[f32], tag_ids: &[String]) -> Result<()> {
        self.pg_record_action(query_embedding, tag_ids).await
    }

    async fn action_suggestions(
        &self,
        query_embedding: &[f32],
        k: usize,
    ) -> Vec<(Vec<String>, f32)> {
        self.pg_action_suggestions(query_embedding, k).await
    }

    // -- store & namespace introspection --------------------------------------

    async fn namespaces(&self) -> Result<Vec<String>> {
        self.pg_namespaces().await
    }

    async fn primary_namespace(&self) -> Result<Option<String>> {
        self.pg_primary_namespace().await
    }

    async fn meta_all(&self) -> Result<BTreeMap<String, String>> {
        self.pg_meta_all().await
    }

    async fn namespace_stats(&self, namespace: &str) -> Result<NamespaceStats> {
        self.pg_namespace_stats(namespace).await
    }

    async fn global_usage_summary(&self, top_limit: usize) -> Result<GlobalUsageSummary> {
        self.pg_global_usage_summary(top_limit).await
    }
}
