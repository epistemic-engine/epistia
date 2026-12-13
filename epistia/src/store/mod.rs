//! Storage seam (`GraphStore`): backend-agnostic async persistence trait.
//!
//! `SqliteStore` implements `GraphStore` by running its synchronous `rusqlite`
//! calls on blocking threads (`tokio::task::spawn_blocking`); future network
//! backends (e.g. `PostgresStore` with `sqlx` + `pgvector`) implement the same
//! trait natively async without touching `Epistia`, `reason`, `tags`, `variants`,
//! `ask`, `ingestion`, `view`, `mcp`, or `manage`.

pub mod meta;
#[cfg(feature = "postgres")]
pub mod postgres;
pub mod sqlite;

#[cfg(feature = "postgres")]
pub use postgres::PostgresStore;
pub use sqlite::{
    SqliteStore, CH_EDGE_JUDGE, CH_EDGE_TRAVERSAL, CH_JUDGE, CH_RECALL, CH_TAG, CH_TRAVERSAL,
};

use std::collections::{BTreeMap, HashMap, HashSet};

use async_trait::async_trait;

use crate::error::Result;
use crate::graph::{Decay, ExpandOpts, PprOpts, PprResult, Subgraph};
use crate::judge::JudgeCaps;
use crate::model::{
    BatchOp, BatchReport, CommunityEdge, ContradictionDetail, Decision, DecisionRecord,
    DecisionSummary, Edge, EdgeEvidenceInput, EdgeEvidenceRow, EdgeFilter, EdgeHistoryRow, EdgeRow,
    EdgeStatus, EdgeUpdate, EdgeUsage, EntityConnectivity, ExistingEdgeMatch, GlobalUsageSummary,
    Hit, LayerImportReport, LayerInfo, LayerMeta, LayerSnapshot, NamespaceStats, Node,
    NodeAliasRow, NodeFilter, NodeMention, NodeSummary, NodeUpdate, NodeUsage, NodeVersion,
    RecallOpts, RelationAliasRow, RelationCount, RelationInverseRow, RelationTag, ResolvedEdgeRow,
    RestoreOutcome, SharedTargetGroup, SourceSpan, TaggedRelationMember,
};

#[allow(clippy::too_many_arguments)]
#[async_trait]
pub trait GraphStore: Send + Sync {
    // -- nodes & vectors ------------------------------------------------------

    async fn add_node(&self, namespace: &str, node: Node) -> Result<String>;

    async fn add_nodes_with_vectors(
        &self,
        namespace: &str,
        items: Vec<(Node, Option<Vec<f32>>)>,
    ) -> Result<Vec<String>>;

    async fn get_node(&self, namespace: &str, id: &str) -> Result<Option<Node>>;

    /// Bi-temporal point-in-time node lookup (Schema v10):
    /// - `known_at`: transaction/system time (`created_at <= known_at`, reconstructing historical
    ///   state from `node_version` and excluding nodes soft-deleted as of `known_at`).
    /// - `as_of`: real-world validity time (`[valid_from, valid_until)`).
    async fn get_node_at(
        &self,
        namespace: &str,
        id: &str,
        as_of: Option<&str>,
        known_at: Option<&str>,
    ) -> Result<Option<Node>>;

    /// Full append-only transaction-time revision history for a node (`node_version` rows
    /// ordered by `version_num ASC`, ending with the current `node` head row where `tx_until = None`).
    async fn node_history(&self, namespace: &str, id: &str) -> Result<Vec<NodeVersion>>;

    /// Full append-only transaction-time revision history for an edge (`edge_history` rows
    /// ordered by `version_num ASC`, ending with the current `edge` head row where `tx_until = None`).
    async fn edge_history(&self, namespace: &str, edge_id: &str) -> Result<Vec<EdgeHistoryRow>>;

    /// Look up an active (non-soft-deleted) node by exact `(namespace, slug)` (Schema v9).
    async fn get_node_by_slug(&self, namespace: &str, slug: &str) -> Result<Option<Node>>;

    async fn node_exists(&self, namespace: &str, id: &str) -> Result<bool>;

    async fn nodes_by_ids(&self, namespace: &str, ids: &[String]) -> Result<Vec<Node>>;

    async fn update_node(&self, namespace: &str, id: &str, u: &NodeUpdate) -> Result<bool>;

    async fn update_node_with_vector(
        &self,
        namespace: &str,
        id: &str,
        u: &NodeUpdate,
        embedding: Option<&[f32]>,
    ) -> Result<bool>;

    async fn delete_node(&self, namespace: &str, id: &str) -> Result<()>;

    /// Soft-delete an active node (`deleted_at = now`), removing it from active search/vectors
    /// while preserving its row and slug for Undo/Restore (Schema v9).
    async fn soft_delete_node(&self, namespace: &str, id: &str) -> Result<bool>;

    /// Restore a soft-deleted node (`deleted_at = NULL`). If its original slug is now held by
    /// another active node in the same namespace, the slug is cleared and reported in `RestoreOutcome`.
    async fn restore_node(&self, namespace: &str, id: &str) -> Result<RestoreOutcome>;

    /// Execute multiple graph mutations in a single atomic transaction (full rollback on any error).
    async fn apply_batch(&self, namespace: &str, ops: Vec<BatchOp>) -> Result<BatchReport>;

    /// Reversible content-node alias (`alias_id -> canonical_id`, Schema v10).
    /// Atomically flattens any existing `X -> alias_id` aliases to `X -> canonical_id`
    /// to preserve the 1-hop invariant. Forbids cross-namespace, `kind='relation'`,
    /// or soft-deleted endpoints.
    async fn alias_node(
        &self,
        namespace: &str,
        alias_id: &str,
        canonical_id: &str,
        source_id: Option<&str>,
        judge_p: Option<f64>,
        decision_id: Option<&str>,
    ) -> Result<()>;

    /// Remove a reversible content-node alias (`node_alias`) without modifying any edges or mentions.
    async fn unalias_node(&self, namespace: &str, alias_id: &str) -> Result<bool>;

    /// List content-node aliases in `namespace` (optionally filtered to one `canonical_id`).
    async fn list_node_aliases(
        &self,
        namespace: &str,
        canonical_id: Option<&str>,
    ) -> Result<Vec<NodeAliasRow>>;

    /// Resolve a node ID through `node_alias` to its canonical ID (returns `id` unchanged if not aliased).
    async fn resolve_canonical_node_id(&self, namespace: &str, id: &str) -> Result<String>;

    /// Raw edge rows incident to any node in `node_ids` or matching `extra_edge_ids`
    /// (including edges on soft-deleted nodes and rejected/superseded edges; used by Undo/Redo snapshots).
    async fn edges_for_nodes_raw(
        &self,
        namespace: &str,
        node_ids: &[String],
        extra_edge_ids: &[String],
    ) -> Result<Vec<EdgeRow>>;

    async fn upsert_vector(&self, namespace: &str, id: &str, embedding: &[f32]) -> Result<()>;

    async fn set_embedder(&self, model: &str, dim: usize) -> Result<()>;

    async fn node_vec_exists(&self) -> bool;

    async fn find_relation_node(
        &self,
        namespace: &str,
        label: &str,
        body: Option<&str>,
    ) -> Result<Option<String>>;

    async fn find_content_node_by_label(
        &self,
        namespace: &str,
        label: &str,
        preferred_kind: Option<&str>,
    ) -> Result<Option<String>>;

    async fn find_relation_by_label(&self, namespace: &str, label: &str) -> Result<Option<String>>;

    async fn find_relation_body_by_label(
        &self,
        namespace: &str,
        rel_label: &str,
    ) -> Result<Option<String>>;

    async fn find_similar_relation_same_label(
        &self,
        namespace: &str,
        rel_label: &str,
        query_vec: &[f32],
        min_cosine: f32,
    ) -> Result<Option<(String, f32)>>;

    async fn relation_nodes(&self, namespace: &str) -> Result<Vec<Node>>;

    async fn content_nodes_summary(&self, namespace: &str) -> Result<Vec<NodeSummary>>;

    async fn list_nodes_by_kind(
        &self,
        namespace: &str,
        kind: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Node>>;

    /// List nodes in one specific `layer` (optionally filtered by `kind`), ordered deterministically.
    async fn list_nodes_in_layer(
        &self,
        namespace: &str,
        layer: &str,
        kind: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Node>>;

    /// Structured, paginated node query supporting `kind`/`kinds`, `layers`, `slug_prefix`,
    /// and parameterized `node.props` predicates (Schema v8).
    async fn query_nodes(&self, namespace: &str, filter: &NodeFilter) -> Result<Vec<Node>>;

    /// Exact row count matching a [`NodeFilter`] (ignoring `limit`/`offset`/`order_by`).
    async fn count_nodes(&self, namespace: &str, filter: &NodeFilter) -> Result<usize>;

    /// Load active content edges (excluding meta-nodes & `summary` nodes) for community detection.
    async fn community_graph_edges(
        &self,
        namespace: &str,
        layers: Option<&[String]>,
        include_tentative: bool,
    ) -> Result<Vec<CommunityEdge>>;

    async fn nodes_by_kind_all_namespaces(
        &self,
        kind: &str,
    ) -> Result<Vec<(String, String, String)>>;

    async fn nearest_content_nodes(
        &self,
        namespace: &str,
        query_vec: &[f32],
        limit: usize,
        min_cosine: f32,
    ) -> Result<Vec<(String, String, String, f32)>>;

    async fn topic_nodes_with_optional_vectors(
        &self,
        namespace: &str,
    ) -> Result<Vec<(String, String, String, Option<Vec<f32>>)>>;

    // -- sources & mentions ---------------------------------------------------

    async fn add_source(&self, uri: &str, mime: Option<&str>, payload: &str) -> Result<String>;

    async fn find_source_in_namespace(
        &self,
        namespace: &str,
        payload: &str,
    ) -> Result<Option<String>>;

    /// Find the most recent `(source_id, sha256, payload)` ingested under `uri` in `namespace`.
    async fn find_latest_source_by_uri(
        &self,
        namespace: &str,
        uri: &str,
    ) -> Result<Option<(String, String, String)>>;

    /// Carry forward `edge_evidence` rows for unchanged document sections from `old_source_id`
    /// to `new_source_id` within `(namespace, layer)` so subsequent updates stay traceable.
    async fn migrate_unchanged_source_evidence(
        &self,
        namespace: &str,
        old_source_id: &str,
        new_source_id: &str,
        layer: &str,
        unchanged_sections: &[String],
    ) -> Result<usize>;

    /// Invalidate `edge_evidence` from `old_source_id` in `(namespace, layer)` (optionally
    /// scoped to `sections`): edges backed by other sources have `judge_p` recomputed;
    /// edges whose sole source was `old_source_id` are closed bi-temporally (`superseded`
    /// + `valid_until = effective_at`). Returns `(evidence_removed, edges_superseded, edges_recomputed)`.
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<(usize, usize, usize)>;

    async fn add_mention(
        &self,
        node_id: &str,
        source_id: &str,
        char_start: i64,
        char_end: i64,
    ) -> Result<String>;

    async fn source_spans_for_nodes(
        &self,
        namespace: &str,
        node_ids: &[String],
        margin_chars: usize,
    ) -> Result<Vec<SourceSpan>>;

    async fn mentions_for_nodes(
        &self,
        ids: &[String],
    ) -> Result<HashMap<String, Vec<NodeMention>>>;

    /// Batch lookup `source_id -> (uri, payload)` for quote verification & provenance.
    async fn sources_by_ids(
        &self,
        source_ids: &[String],
    ) -> Result<HashMap<String, (String, String)>>;

    // -- edges, lifecycle & contradictions ------------------------------------

    async fn add_edge(&self, namespace: &str, edge: Edge) -> Result<String>;

    async fn get_edge(&self, namespace: &str, id: &str) -> Result<Option<EdgeRow>>;

    /// Field-level edge update (including RFC 7396 merge patch on `edge.props`, Schema v10).
    async fn update_edge(&self, namespace: &str, id: &str, u: &EdgeUpdate) -> Result<bool>;

    /// Structured, paginated edge query supporting endpoints, relation, status, layer,
    /// `as_of`, and parameterized `edge.props` predicates (Schema v10).
    async fn query_edges(&self, namespace: &str, filter: &EdgeFilter) -> Result<Vec<ResolvedEdgeRow>>;

    async fn has_active_edge(
        &self,
        namespace: &str,
        src: &str,
        rel_label: &str,
        dst: &str,
    ) -> Result<bool>;

    /// Look up an existing (`confirmed`, `proposed`, or `rejected`) edge matching
    /// `(src, normalized rel_label, dst)` in `namespace` for multi-source corroboration.
    async fn find_edge_by_endpoints_and_rel(
        &self,
        namespace: &str,
        src: &str,
        rel_label: &str,
        dst: &str,
    ) -> Result<Option<ExistingEdgeMatch>>;

    /// Insert or refresh a per-source corroborating evidence row for an edge.
    /// Returns `true` if a new or updated quote needs P1 entailment scoring.
    async fn upsert_edge_evidence(
        &self,
        namespace: &str,
        ev: EdgeEvidenceInput,
    ) -> Result<bool>;

    /// Fetch all per-source evidence rows (`edge_evidence` joined with `source.uri`)
    /// for the given edge IDs in `namespace`.
    async fn edge_evidence_for_edges(
        &self,
        namespace: &str,
        edge_ids: &[String],
    ) -> Result<HashMap<String, Vec<EdgeEvidenceRow>>>;

    /// Distinct corroborating source count per edge (`edge_evidence`).
    async fn edge_source_counts(
        &self,
        namespace: &str,
        edge_ids: &[String],
    ) -> Result<HashMap<String, usize>>;

    /// Record Kev's P1 entailment probability for a single `(edge_id, source_id)` evidence row.
    async fn record_edge_evidence_judgement(
        &self,
        namespace: &str,
        edge_id: &str,
        source_id: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<()>;

    /// Recompute `edge.judge_p` (and `edge.status`, unless manually reviewed or superseded)
    /// from all judged `edge_evidence` rows using damped log-odds (`alpha`, `margin`).
    async fn recompute_edge_corroboration(
        &self,
        namespace: &str,
        edge_id: &str,
        alpha: f32,
        margin: f32,
    ) -> Result<Option<(f32, EdgeStatus)>>;

    // -- overlay layers -------------------------------------------------------

    /// Create or update metadata for an overlay layer in `namespace`.
    async fn upsert_layer(&self, namespace: &str, meta: LayerMeta) -> Result<()>;

    /// List all layers in `namespace` (union of `layer_meta` and layers present in
    /// `node`/`edge`) with live node and edge counts, sorted by `(sort_order, name)`.
    async fn list_layers(&self, namespace: &str) -> Result<Vec<LayerInfo>>;

    /// Delete every edge and node belonging to `layer` in `namespace` (plus its
    /// `layer_meta` row). Refuses deleting `"base"`. Returns `(nodes_deleted, edges_deleted)`.
    async fn delete_layer(&self, namespace: &str, layer: &str) -> Result<(usize, usize)>;

    /// Check whether `layer` is marked read-only in `layer_meta`.
    async fn layer_is_readonly(&self, namespace: &str, layer: &str) -> Result<bool>;

    /// Export a portable snapshot of nodes (with optional embeddings), edges,
    /// sources, and mentions from `namespace` (optionally filtered to `layers`).
    async fn export_layer_snapshot(
        &self,
        namespace: &str,
        layers: Option<&[String]>,
    ) -> Result<LayerSnapshot>;

    /// Idempotently import/synchronize a `LayerSnapshot` into `target_layer` of
    /// `namespace` (preserving existing UUIDs so cross-layer edges from other
    /// layers remain intact), and update `layer_meta` (`readonly`, `source_ref`).
    async fn apply_layer_snapshot(
        &self,
        namespace: &str,
        target_layer: &str,
        snapshot: LayerSnapshot,
        readonly: bool,
        source_ref: Option<&str>,
    ) -> Result<LayerImportReport>;

    async fn proposed_edges(&self, namespace: &str) -> Result<Vec<EdgeRow>>;

    async fn edges_between(&self, namespace: &str, src: &str, dst: &str) -> Result<Vec<EdgeRow>>;

    async fn resolved_edges(
        &self,
        namespace: &str,
        statuses: &[EdgeStatus],
        as_of: Option<&str>,
    ) -> Result<Vec<ResolvedEdgeRow>>;

    async fn resolved_edges_for_node(
        &self,
        namespace: &str,
        node_id: &str,
    ) -> Result<Vec<ResolvedEdgeRow>>;

    async fn resolved_edges_by_ids(&self, edge_ids: &[String]) -> Result<Vec<ResolvedEdgeRow>>;

    async fn edge_endpoints_for_relations(&self, rel_ids: &[String]) -> Result<Vec<(String, String)>>;

    async fn set_edge_judgement(
        &self,
        namespace: &str,
        id: &str,
        judge_p: f32,
        status: &str,
    ) -> Result<()>;

    async fn set_edge_status(&self, namespace: &str, id: &str, status: &str) -> Result<bool>;

    async fn review_edge(
        &self,
        namespace: &str,
        id: &str,
        status: EdgeStatus,
        reason: Option<&str>,
    ) -> Result<bool>;

    async fn supersede_edge(
        &self,
        namespace: &str,
        old_edge_id: &str,
        new_edge_id: &str,
        reason: Option<&str>,
    ) -> Result<()>;

    async fn add_contradiction(
        &self,
        edge_a: &str,
        edge_b: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<String>;

    async fn resolve_contradiction(
        &self,
        namespace: &str,
        contradiction_id: &str,
        winner_edge_id: Option<&str>,
        loser_status: EdgeStatus,
        reason: Option<&str>,
    ) -> Result<(String, String)>;

    async fn open_contradictions(&self, namespace: &str) -> Result<Vec<ContradictionDetail>>;

    async fn contradictions_for_edges(
        &self,
        edge_ids: &[String],
    ) -> Result<Vec<ContradictionDetail>>;

    // -- search, expansion & PPR ----------------------------------------------

    async fn recall(
        &self,
        namespace: &str,
        query: &str,
        vec: Option<&[f32]>,
        opts: &RecallOpts,
    ) -> Result<Vec<Hit>>;

    async fn recall_text(
        &self,
        namespace: &str,
        query: &str,
        opts: &RecallOpts,
    ) -> Result<Vec<Hit>>;

    async fn recall_vectorized(
        &self,
        namespace: &str,
        query: &str,
        query_vec: &[f32],
        opts: &RecallOpts,
    ) -> Result<Vec<Hit>>;

    async fn expand(
        &self,
        namespace: &str,
        opts: &ExpandOpts,
        decay: &Decay,
    ) -> Result<Subgraph>;

    async fn ppr_rank(
        &self,
        namespace: &str,
        opts: &PprOpts,
        decay: &Decay,
    ) -> Result<PprResult>;

    // -- symbolic & tag-aware queries -----------------------------------------

    async fn shared_targets(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
    ) -> Result<Vec<SharedTargetGroup>>;

    async fn shared_targets_as_of(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<Vec<SharedTargetGroup>>;

    async fn relation_counts(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
    ) -> Result<Vec<RelationCount>>;

    async fn relation_counts_as_of(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<Vec<RelationCount>>;

    async fn find_exact_label_matches(
        &self,
        namespace: &str,
        text: &str,
        limit: usize,
    ) -> Result<Vec<(String, String)>>;

    async fn entity_pair_connectivity(
        &self,
        namespace: &str,
        node_ids: &[String],
    ) -> Result<EntityConnectivity>;

    async fn nodes_missing_relation(
        &self,
        namespace: &str,
        kind: Option<&str>,
        rel_label: &str,
        outgoing: bool,
    ) -> Result<Vec<Node>>;

    async fn nodes_missing_relation_as_of(
        &self,
        namespace: &str,
        kind: Option<&str>,
        rel_label: &str,
        outgoing: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<Node>>;

    async fn shared_targets_for_tag(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
    ) -> Result<Vec<SharedTargetGroup>>;

    async fn shared_targets_for_tag_as_of(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<SharedTargetGroup>>;

    async fn relation_counts_for_tag(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
    ) -> Result<(Option<RelationCount>, Vec<RelationCount>)>;

    async fn relation_counts_for_tag_as_of(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<(Option<RelationCount>, Vec<RelationCount>)>;

    async fn nodes_missing_relation_for_tag(
        &self,
        namespace: &str,
        kind: Option<&str>,
        label_id: &str,
        outgoing: bool,
        query_flipped: bool,
    ) -> Result<Vec<Node>>;

    async fn nodes_missing_relation_for_tag_as_of(
        &self,
        namespace: &str,
        kind: Option<&str>,
        label_id: &str,
        outgoing: bool,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<Node>>;

    // -- relation tags, aliases, inverses & variants --------------------------

    async fn namespace_schema_summary(
        &self,
        namespace: &str,
    ) -> Result<(Vec<String>, Vec<String>)>;

    async fn top_relation_labels(
        &self,
        namespace: &str,
        limit: usize,
    ) -> Result<Vec<(String, usize)>>;

    async fn list_relation_tags(&self, namespace: &str) -> Result<Vec<RelationTag>>;

    async fn find_tag_by_label(
        &self,
        namespace: &str,
        label: &str,
    ) -> Result<Option<RelationTag>>;

    async fn upsert_label_meta(
        &self,
        namespace: &str,
        label_id: &str,
        directional: bool,
        threshold: f32,
        source: &str,
        last_checked_at: Option<&str>,
    ) -> Result<()>;

    async fn update_label_watermark(
        &self,
        namespace: &str,
        label_id: &str,
        last_checked_at: &str,
    ) -> Result<()>;

    async fn upsert_node_label(
        &self,
        namespace: &str,
        node_id: &str,
        label_id: &str,
        orientation: &str,
        p: f32,
        source: &str,
        decision_id: Option<&str>,
    ) -> Result<()>;

    async fn tag_assignments_for_label(
        &self,
        namespace: &str,
        label_id: &str,
    ) -> Result<Vec<TaggedRelationMember>>;

    async fn relation_nodes_with_edges(
        &self,
        namespace: &str,
        after_created_at: Option<&str>,
    ) -> Result<Vec<(Node, String, usize)>>;

    async fn latest_relation_created_at(&self, namespace: &str) -> Result<Option<String>>;

    async fn relation_vectors(
        &self,
        namespace: &str,
        only_untagged: bool,
    ) -> Result<Vec<(String, String, String, usize, Vec<f32>)>>;

    async fn embedded_relations(
        &self,
        namespace: Option<&str>,
    ) -> Result<Vec<(NodeSummary, Vec<f32>)>>;

    async fn existing_variant_alias_pairs(
        &self,
        namespace: &str,
    ) -> Result<HashSet<(String, String)>>;

    async fn inverse_ids(&self, namespace: &str, rel_id: &str) -> Result<Vec<String>>;

    async fn relation_aliases(&self, namespace: &str) -> Result<Vec<RelationAliasRow>>;

    async fn relation_inverses(&self, namespace: &str) -> Result<Vec<RelationInverseRow>>;

    async fn all_relation_inverses(&self) -> Result<Vec<(String, String)>>;

    async fn aliased_relation_ids(&self, namespace: &str) -> Result<Vec<String>>;

    async fn add_alias(
        &self,
        alias_id: &str,
        canonical_id: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<()>;

    async fn remove_alias(&self, namespace: &str, alias_id: &str) -> Result<bool>;

    async fn add_inverse(
        &self,
        rel_a: &str,
        rel_b: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<()>;

    // -- judge metadata & decision archive ------------------------------------

    async fn judge_caps(&self, model: &str) -> Result<Option<JudgeCaps>>;

    async fn set_judge_caps(&self, model: &str, caps: &JudgeCaps) -> Result<()>;

    async fn clear_judge_caps(&self, model: &str) -> Result<()>;

    async fn log_decision(&self, d: &Decision) -> Result<()>;

    async fn decisions_list(
        &self,
        namespace: &str,
        qtype: Option<&str>,
        limit: usize,
    ) -> Result<Vec<DecisionSummary>>;

    async fn decisions_for_node(
        &self,
        namespace: &str,
        node_id: &str,
        limit: usize,
    ) -> Result<Vec<DecisionSummary>>;

    async fn get_decision(&self, id: &str) -> Result<Option<DecisionRecord>>;

    // -- usage & action memory ------------------------------------------------

    fn record_usage(&self, ids: &[String], channel: usize);

    fn record_edge_usage(&self, ids: &[String], channel: usize);

    async fn flush_usage(&self);

    async fn usage_for(&self, ids: &[String]) -> HashMap<String, (i64, f64)>;

    async fn node_usage_stats(
        &self,
        namespace: &str,
        ids: &[String],
    ) -> HashMap<String, NodeUsage>;

    async fn edge_usage_stats(
        &self,
        namespace: &str,
        ids: &[String],
    ) -> HashMap<String, EdgeUsage>;

    async fn record_action(&self, query_embedding: &[f32], tag_ids: &[String]) -> Result<()>;

    async fn action_suggestions(
        &self,
        query_embedding: &[f32],
        k: usize,
    ) -> Vec<(Vec<String>, f32)>;

    // -- store & namespace introspection --------------------------------------

    async fn namespaces(&self) -> Result<Vec<String>>;

    async fn primary_namespace(&self) -> Result<Option<String>>;

    async fn meta_all(&self) -> Result<BTreeMap<String, String>>;

    async fn namespace_stats(&self, namespace: &str) -> Result<NamespaceStats>;

    async fn global_usage_summary(&self, top_limit: usize) -> Result<GlobalUsageSummary>;
}
