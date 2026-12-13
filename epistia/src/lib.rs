//! Epistia — a persistent knowledge graph with hybrid search and decision-model
//! reasoning over one SQLite file.
//!
//! # Quickstart (~10 lines)
//!
//! ```no_run
//! use epistia::{Epistia, Node, Edge, ReasonOpts, RecallOpts};
//!
//! # async fn example() -> epistia::Result<()> {
//! let c = Epistia::builder()
//!     .sqlite("./epistia.db")
//!     .namespace("project-a")
//!     .embedder(epistia::embed::ollama("http://127.0.0.1:11434", "qwen3-embedding:4b", 1024))
//!     .judge(epistia::judge::systemone("http://127.0.0.1:11434", "kev:9b-nvfp4", None))
//!     .build().await?;
//!
//! let db_host  = c.add_node(Node::new("entity", "DB-Primary", "PostgreSQL server at 192.0.2.55")).await?;
//! let app_node = c.add_node(Node::new("entity", "App-Worker", "Application VM at 192.0.2.70")).await?;
//! let rel = c.relation("runs on", "The subject is hosted and executed on the object machine.").await?;
//! c.add_edge(Edge::proposed(&app_node, &rel, &db_host)).await?;
//! c.entail_pending(ReasonOpts::default()).await?;          // P1: judge the proposed edge
//! let hits = c.recall("database", RecallOpts::hybrid(10)).await?;
//! let answer = c.reason("where is the database?", ReasonOpts::default()).await?;
//! # Ok(())
//! # }
//! ```
//!
//! With no providers configured the crate still works as a graph with
//! full-text search (D18) — `Epistia::open("./epistia.db")` needs no network.
//! Configuration: `epistia.yaml` (or `.toml`) + `EPISTIA_*` env vars, and a
//! **db sidecar** `<dbfile>.yaml` that travels with the database (D46) —
//! any client opening the file discovers its providers automatically.
//! Precedence: process config < sidecar < env < builder.
//! `Epistia::configured().await?` wires it all up.
//!
//! The public API is **async** (D44); the SQLite store underneath is
//! synchronous and runs on blocking threads behind the `GraphStore` seam.

pub mod app;
pub mod communities;
pub mod config;
pub mod corroboration;
pub mod diff;
pub mod embed;
pub mod error;
pub mod graph;
pub mod judge;
pub mod model;
pub mod reason;
pub mod search;
pub mod store;
pub mod tags;
pub mod temporal;
pub mod variants;

pub use app::{AppHandle, AppStore};
pub use communities::{
    detect_communities, format_summary_body, parse_summary_meta, summary_slug,
    CommunityDetectionResult, CommunityFact, CommunityOpts, DetectedCommunity, MacroCommunity,
    SummaryNodeMeta,
};
pub use config::{Config, LlmProfileConfig, ProfileConfig};
pub use diff::{DiffReport, SourceVersionInput, VersionedEdgeSpec, VersionedNodeSpec};
pub use embed::{Embedder, OllamaEmbedder, OpenAiEmbedder, DEFAULT_MAX_EMBED_CHARS};
pub use error::{Error, Result};
pub use graph::{Decay, ExpandOpts, PprHit, PprOpts, PprResult, Subgraph, SubgraphEdge, SubgraphNode};
pub use judge::{
    is_fallback_eligible, Answer, AnswerValue, FallbackJudge, Gate, Judge, JudgeCaps, Judgement,
    QType, Questions, ReasonOpts, SystemOneJudge, DEFAULT_FALLBACK_COOLDOWN_SECS,
};
pub use corroboration::{
    classify_edge_status, combine_answer_and_path_p, combine_corroboration_p, edge_certainty_band,
    edge_confidence_weight, DEFAULT_CORROBORATION_ALPHA, DEFAULT_LOW_CONFIDENCE_MIN_P,
    DEFAULT_MIN_TENTATIVE_P,
};
pub use model::{
    kind_matches_filter, normalize_layer_name, structural_role, validate_prop_path,
    validate_props_object, BatchOp, BatchReport, CommunityEdge, ContradictionDetail,
    ContradictionEdgeSummary, Decision, DecisionRecord, DecisionSummary, Edge, EdgeEvidenceInput,
    EdgeEvidenceRow, EdgeFilter, EdgeHistoryRow, EdgeRow, EdgeStatus, EdgeUpdate, EdgeUsage,
    EntityConnectivity, ExistingEdgeMatch, GlobalUsageRow, GlobalUsageSummary, Hit, HitSource,
    LayerImportReport, LayerInfo, LayerMeta, LayerSnapshot, NamespaceStats, Node, NodeAliasRow,
    NodeFilter, NodeMention, NodeOrder, NodeSummary, NodeUpdate, NodeUsage, NodeVersion,
    PropFilter, PropsPatch, RecallMode, RecallOpts, RelationAliasRow, RelationCount,
    RelationInverseRow, RelationTag, ResolvedEdgeRow, ResolvedTag, RestoreOutcome,
    SharedTargetGroup, SlugPatch, SourceSpan, TagResolveOpts, TaggedRelationMember, ValidTimePatch,
    DEFAULT_LAYER, DEFAULT_TAG_THRESHOLD,
};
pub use reason::{ClaimCheck, EdgeEntailment, JudgeCallStats, Provenance, ReasonAnswer};
pub use store::{GraphStore, SqliteStore};
#[cfg(feature = "postgres")]
pub use store::PostgresStore;
pub use tags::{ClusterInduceOpts, ClusterInduceReport, ClusterInduceSummary, DEFAULT_CLUSTER_THRESHOLD};
pub use temporal::{
    intervals_overlap, is_valid_at, next_monotonic_utc, normalize_timestamp, now_utc_iso,
    validate_validity_interval,
};
pub use variants::{
    VariantLinkOpts, VariantLinkRecord, VariantLinkReport, DEFAULT_ALIAS_COSINE,
    DEFAULT_VARIANT_COSINE, DEFAULT_VARIANT_THRESHOLD,
};

use std::path::PathBuf;
use std::sync::Arc;

/// The facade. One `GraphStore` backend, optional `AppStore` backend, one default namespace (D13/D26).
pub struct Epistia {
    store: Arc<dyn GraphStore>,
    app_store: Option<Arc<dyn AppStore>>,
    embedder: Option<Arc<dyn Embedder>>,
    judge: Option<Arc<dyn Judge>>,
    namespace: String,
    default_margin: f32,
    default_tag_threshold: f32,
    include_tentative: bool,
    min_tentative_p: f32,
    corroboration_alpha: f32,
    active_profile: Option<String>,
    fallback_profile: Option<String>,
    available_profiles: Vec<String>,
    max_embed_chars: usize,
}

impl Epistia {
    /// Open with the default namespace and no providers — a working local
    /// knowledge graph with full-text search (D18) and `epistia::app` store.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self> {
        let sqlite = Arc::new(SqliteStore::open(path.into())?);
        let store: Arc<dyn GraphStore> = sqlite.clone();
        let app_store: Option<Arc<dyn AppStore>> = Some(sqlite);
        Ok(Self {
            store,
            app_store,
            embedder: None,
            judge: None,
            namespace: "default".to_string(),
            default_margin: ReasonOpts::default().margin,
            default_tag_threshold: DEFAULT_TAG_THRESHOLD,
            include_tentative: true,
            min_tentative_p: DEFAULT_MIN_TENTATIVE_P,
            corroboration_alpha: DEFAULT_CORROBORATION_ALPHA,
            active_profile: None,
            fallback_profile: None,
            available_profiles: Vec::new(),
            max_embed_chars: DEFAULT_MAX_EMBED_CHARS,
        })
    }

    pub fn builder() -> Builder {
        Builder {
            path: None,
            postgres_url: None,
            store: None,
            app_store: None,
            namespace: None,
            profile: None,
            embedder: None,
            judge: None,
            config: None,
            max_embed_chars: None,
        }
    }

    /// Build from `epistia.yaml`/`epistia.toml` + db sidecar + `EPISTIA_*` env
    /// (precedence: process < sidecar < env < builder, D46).
    pub async fn configured() -> Result<Self> {
        Self::builder().config(Config::process_file()?).build().await
    }

    /// Build from an explicit configuration value.
    pub async fn from_config(cfg: Config) -> Result<Self> {
        Self::builder().config(cfg).build().await
    }

    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    /// Cheap shallow clone targeting a different namespace on the same SQLite store
    /// and provider handles (used by multi-namespace studio/UI ingestion).
    pub fn with_namespace(&self, ns: impl Into<String>) -> Self {
        Self {
            store: Arc::clone(&self.store),
            app_store: self.app_store.clone(),
            embedder: self.embedder.clone(),
            judge: self.judge.clone(),
            namespace: ns.into(),
            default_margin: self.default_margin,
            default_tag_threshold: self.default_tag_threshold,
            include_tentative: self.include_tentative,
            min_tentative_p: self.min_tentative_p,
            corroboration_alpha: self.corroboration_alpha,
            active_profile: self.active_profile.clone(),
            fallback_profile: self.fallback_profile.clone(),
            available_profiles: self.available_profiles.clone(),
            max_embed_chars: self.max_embed_chars,
        }
    }

    pub fn store(&self) -> &dyn GraphStore {
        self.store.as_ref()
    }

    pub fn store_arc(&self) -> Arc<dyn GraphStore> {
        Arc::clone(&self.store)
    }

    /// Reusable application-state facade (`DocumentStore`, `ThreadStore`, `AuditStore`, `UndoRedoEngine`)
    /// bound to this instance's active namespace.
    pub fn app(&self) -> Result<AppHandle<'_>> {
        let store = self
            .app_store
            .as_deref()
            .ok_or_else(|| Error::Other("AppStore not configured on this Epistia instance".into()))?;
        Ok(AppHandle::new(self, store))
    }

    /// Direct access to the underlying `AppStore` trait object (if configured).
    pub fn app_store(&self) -> Option<&dyn AppStore> {
        self.app_store.as_deref()
    }

    /// Shared `Arc<dyn AppStore>` handle (if configured).
    pub fn app_store_arc(&self) -> Option<Arc<dyn AppStore>> {
        self.app_store.clone()
    }

    pub fn embedder(&self) -> Option<&Arc<dyn Embedder>> {
        self.embedder.as_ref()
    }

    /// Active hybrid profile name (if configured via `<db>.yaml` `profile:`, `EPISTIA_PROFILE`, or builder).
    pub fn active_profile(&self) -> Option<&str> {
        self.active_profile.as_deref()
    }

    /// Configured automatic fallback profile name (`None` when fallback is disabled).
    pub fn fallback_profile(&self) -> Option<&str> {
        self.fallback_profile.as_deref()
    }

    /// All named profiles declared in the merged configuration.
    pub fn available_profiles(&self) -> &[String] {
        &self.available_profiles
    }

    pub fn judge_provider(&self) -> Option<&Arc<dyn Judge>> {
        self.judge.as_ref()
    }

    /// Domain-configured default decision margin (from `<db>.yaml` `judge.default_margin`
    /// or `EPISTIA_JUDGE_DEFAULT_MARGIN`, defaulting to `0.20`).
    pub fn default_margin(&self) -> f32 {
        self.default_margin
    }

    /// Configured default judge probability threshold for relation tag assignment / induction
    /// (from `<db>.yaml` `judge.tag_threshold` or `EPISTIA_TAG_THRESHOLD`, defaulting to `0.85`).
    pub fn default_tag_threshold(&self) -> f32 {
        self.default_tag_threshold
    }

    /// Whether `tentative` (`proposed` with `judge_p >= min_tentative_p`) edges participate
    /// in default traversal, PPR, and reasoning (default `true`; strict DBs set `false`).
    pub fn include_tentative(&self) -> bool {
        self.include_tentative
    }

    /// Lower bound for `tentative` edge participation (default `0.50`).
    pub fn min_tentative_p(&self) -> f32 {
        self.min_tentative_p
    }

    /// Effective optional tentative threshold (`Some(min_tentative_p)` when enabled, else `None`).
    pub fn default_min_tentative_p(&self) -> Option<f32> {
        self.include_tentative.then_some(self.min_tentative_p)
    }

    /// Multi-source log-odds corroboration damping factor `alpha` (default `0.70`).
    pub fn corroboration_alpha(&self) -> f32 {
        self.corroboration_alpha
    }

    /// Configured safe character limit for `embed_node_text` (default `DEFAULT_MAX_EMBED_CHARS = 12_000`; `0` disables).
    pub fn max_embed_chars(&self) -> usize {
        self.max_embed_chars
    }

    /// Format `(label, body)` for embedding using this instance's configured `max_embed_chars`.
    pub fn embed_node_text(&self, label: &str, body: &str) -> String {
        embed::embed_text_capped(label, body, self.max_embed_chars)
    }

    /// Judge passthrough (§10): score typed questions against a shared state
    /// without touching the graph. Every call is logged and replayable (D8).
    /// Low-margin answers come back flagged `BelowMargin`, unacted-on (D39).
    pub async fn judge(&self, state: serde_json::Value, questions: Questions) -> Result<Judgement> {
        self.judge_with(state, questions, ReasonOpts::default()).await
    }

    pub async fn judge_with(
        &self,
        state: serde_json::Value,
        questions: Questions,
        opts: ReasonOpts,
    ) -> Result<Judgement> {
        let j = self.judge.as_ref().ok_or(Error::NoJudge)?;
        reason::ask_logged(self.store.as_ref(), j.as_ref(), &self.namespace, &state, &questions, &opts).await
    }

    /// Detect thematic communities in this namespace via pure-Rust Louvain modularity optimization.
    pub async fn detect_communities(
        &self,
        opts: &CommunityOpts,
    ) -> Result<CommunityDetectionResult> {
        communities::detect_communities(self.store.as_ref(), &self.namespace, opts).await
    }

    // -- reasoning (Phase 4, §8 patterns) -------------------------------------

    /// P2 over a funnelled, expanded, budget-pruned subgraph. Returns the
    /// winning node with probability/margin/gate, `p_relevant` on the hits,
    /// provenance and `pruned[]`. Low-margin answers are flagged, not acted
    /// on (D39).
    pub async fn reason(&self, query: &str, opts: ReasonOpts) -> Result<ReasonAnswer> {
        self.reason_with(query, opts, 25, 2).await
    }

    pub async fn reason_with(&self, query: &str, opts: ReasonOpts, funnel: usize, hops: u8) -> Result<ReasonAnswer> {
        self.reason_with_kind(query, opts, funnel, hops, None).await
    }

    /// P2 choice reasoning optionally restricted to a specific content node `kind`
    /// (e.g. `"entity"` for "which system/server/tool...?" lookups so sub-concepts
    /// and benchmark facts do not split probability mass with named systems).
    pub async fn reason_with_kind(
        &self,
        query: &str,
        mut opts: ReasonOpts,
        funnel: usize,
        hops: u8,
        kind: Option<&str>,
    ) -> Result<ReasonAnswer> {
        let j = self.judge.as_ref().ok_or(Error::NoJudge)?;
        if opts.min_tentative_p.is_none() {
            opts.min_tentative_p = self.default_min_tentative_p();
        }
        reason::reason_query_with_kind(
            self.store.as_ref(), j.as_ref(), self.embedder.as_deref(),
            &self.namespace, query, &opts, funnel, hops, kind,
        ).await
    }

    /// P1: entail every `proposed` edge, batched per shared state (C1).
    /// Gated answers confirm/reject; BelowMargin leaves the edge proposed.
    pub async fn entail_pending(&self, opts: ReasonOpts) -> Result<Vec<EdgeEntailment>> {
        let j = self.judge.as_ref().ok_or(Error::NoJudge)?;
        reason::entail_pending_with_alpha(
            self.store.as_ref(),
            j.as_ref(),
            &self.namespace,
            &opts,
            self.corroboration_alpha,
        )
        .await
    }

    /// Single free-text claim against a caller state. Quantified/negated
    /// claims are refused (D35) — decompose to atomic positive claims first.
    pub async fn entail_claim(&self, state: serde_json::Value, claim: &str, opts: ReasonOpts) -> Result<Answer> {
        let j = self.judge.as_ref().ok_or(Error::NoJudge)?;
        reason::entail_claim(self.store.as_ref(), j.as_ref(), &self.namespace, &state, claim, &opts).await
    }

    /// C1-batched atomic positive claim checks over `(subject_node_id, claim)` pairs.
    /// Enforces D35 on every claim and splits automatically under state/question budgets.
    pub async fn entail_claims_batch(
        &self,
        claims: &[(String, String)],
        hops: u8,
        mut opts: ReasonOpts,
    ) -> Result<(Vec<ClaimCheck>, Vec<JudgeCallStats>)> {
        let j = self.judge.as_ref().ok_or(Error::NoJudge)?;
        if opts.min_tentative_p.is_none() {
            opts.min_tentative_p = self.default_min_tentative_p();
        }
        reason::entail_claims_batch(self.store.as_ref(), j.as_ref(), &self.namespace, claims, hops, &opts).await
    }

    /// Focused variant of `entail_claims_batch` ensuring `priority_edge_ids` (e.g.
    /// multi-hop bridge edges selected during judge-guided beam expansion) are always
    /// included in the shared state with top priority.
    pub async fn entail_claims_batch_focused(
        &self,
        claims: &[(String, String)],
        hops: u8,
        priority_edge_ids: &[String],
        mut opts: ReasonOpts,
    ) -> Result<(Vec<ClaimCheck>, Vec<JudgeCallStats>)> {
        let j = self.judge.as_ref().ok_or(Error::NoJudge)?;
        if opts.min_tentative_p.is_none() {
            opts.min_tentative_p = self.default_min_tentative_p();
        }
        reason::entail_claims_batch_focused(
            self.store.as_ref(),
            j.as_ref(),
            &self.namespace,
            claims,
            hops,
            priority_edge_ids,
            &opts,
        )
        .await
    }

    /// Symbolic SQL check: find all targets shared by ≥ 2 confirmed sources under the same relation.
    pub async fn shared_targets(&self, rel_label: Option<&str>) -> Result<Vec<SharedTargetGroup>> {
        self.shared_targets_as_of(rel_label, None).await
    }

    /// Bi-temporal `shared_targets` at `as_of` (`None` = active at `now`).
    pub async fn shared_targets_as_of(
        &self,
        rel_label: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<Vec<SharedTargetGroup>> {
        self.store.shared_targets_as_of(&self.namespace, rel_label, as_of).await
    }

    /// Symbolic SQL check: count confirmed edges per normalized relation label.
    pub async fn relation_counts(&self, rel_label: Option<&str>) -> Result<Vec<RelationCount>> {
        self.relation_counts_as_of(rel_label, None).await
    }

    /// Bi-temporal `relation_counts` at `as_of` (`None` = active at `now`).
    pub async fn relation_counts_as_of(
        &self,
        rel_label: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<Vec<RelationCount>> {
        self.store.relation_counts_as_of(&self.namespace, rel_label, as_of).await
    }

    /// Symbolic SQL check: list content nodes in the namespace (optionally filtered by kind).
    pub async fn list_nodes_by_kind(&self, kind: Option<&str>, limit: usize) -> Result<Vec<Node>> {
        self.store.list_nodes_by_kind(&self.namespace, kind, limit).await
    }

    /// Deterministically find content nodes whose exact label appears on word boundaries in `text`.
    pub async fn find_exact_label_matches(
        &self,
        text: &str,
        limit: usize,
    ) -> Result<Vec<(String, String)>> {
        self.store.find_exact_label_matches(&self.namespace, text, limit).await
    }

    /// Deterministically check whether a set of exact-matched entities share any confirmed
    /// direct edge or common source document in this namespace.
    pub async fn entity_pair_connectivity(&self, node_ids: &[String]) -> Result<EntityConnectivity> {
        self.store.entity_pair_connectivity(&self.namespace, node_ids).await
    }

    /// Symbolic SQL check: find content nodes lacking a confirmed outgoing (or incoming) relation.
    pub async fn nodes_missing_relation(
        &self,
        kind: Option<&str>,
        rel_label: &str,
        outgoing: bool,
    ) -> Result<Vec<Node>> {
        self.nodes_missing_relation_as_of(kind, rel_label, outgoing, None).await
    }

    /// Bi-temporal `nodes_missing_relation` at `as_of` (`None` = active at `now`).
    pub async fn nodes_missing_relation_as_of(
        &self,
        kind: Option<&str>,
        rel_label: &str,
        outgoing: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<Node>> {
        self.store
            .nodes_missing_relation_as_of(&self.namespace, kind, rel_label, outgoing, as_of)
            .await
    }

    // -- relation tags & tag-aware SQL checks (TODO #2) -----------------------

    /// List all `kind='label'` relation tags in this namespace.
    pub async fn list_relation_tags(&self) -> Result<Vec<RelationTag>> {
        self.store.list_relation_tags(&self.namespace).await
    }

    // -- overlay layers (schema v7) -------------------------------------------

    /// Create or update metadata for an overlay layer in this namespace.
    pub async fn upsert_layer(&self, meta: LayerMeta) -> Result<()> {
        self.store.upsert_layer(&self.namespace, meta).await
    }

    /// List all overlay layers in this namespace with live node and edge counts.
    pub async fn list_layers(&self) -> Result<Vec<LayerInfo>> {
        self.store.list_layers(&self.namespace).await
    }

    /// Delete every node and edge owned by `layer` in this namespace (plus its
    /// `layer_meta` row). Refuses deleting `"base"`. Returns `(nodes_deleted, edges_deleted)`.
    pub async fn delete_layer(&self, layer: &str) -> Result<(usize, usize)> {
        self.store.delete_layer(&self.namespace, layer).await
    }

    /// Check whether `layer` is marked read-only in this namespace.
    pub async fn layer_is_readonly(&self, layer: &str) -> Result<bool> {
        self.store.layer_is_readonly(&self.namespace, layer).await
    }

    /// Export a portable snapshot of nodes (with optional embeddings), edges,
    /// sources, and mentions from this namespace (optionally restricted to `layers`).
    pub async fn export_layer_snapshot(
        &self,
        layers: Option<&[String]>,
    ) -> Result<LayerSnapshot> {
        self.store.export_layer_snapshot(&self.namespace, layers).await
    }

    /// Idempotently import/synchronize an external `GraphStore` namespace (or subset of
    /// its layers) into `target_layer` of this namespace, preserving node UUIDs so
    /// cross-layer edges from other layers stay intact.
    pub async fn import_layer_from_store(
        &self,
        source: &dyn GraphStore,
        source_ns: &str,
        source_layers: Option<&[String]>,
        target_layer: &str,
        readonly: bool,
        source_ref: Option<&str>,
    ) -> Result<LayerImportReport> {
        let snap = source.export_layer_snapshot(source_ns, source_layers).await?;
        self.store
            .apply_layer_snapshot(&self.namespace, target_layer, snap, readonly, source_ref)
            .await
    }

    /// Convenience wrapper: open an external SQLite Epistia database and import its
    /// `source_ns` (optionally filtered to `source_layers`) into `target_layer`.
    pub async fn import_layer_from_sqlite(
        &self,
        source_path: impl AsRef<std::path::Path>,
        source_ns: &str,
        source_layers: Option<&[String]>,
        target_layer: &str,
        readonly: bool,
    ) -> Result<LayerImportReport> {
        let p = source_path.as_ref().to_path_buf();
        let source_ref = format!("{}#{}", p.display(), source_ns);
        let src_store = tokio::task::spawn_blocking(move || SqliteStore::open(&p)).await??;
        self.import_layer_from_store(
            &src_store,
            source_ns,
            source_layers,
            target_layer,
            readonly,
            Some(&source_ref),
        )
        .await
    }

    /// 4-step relation tag resolution & on-the-fly induction (exact -> semantic+judge -> induce).
    pub async fn resolve_or_induce_tag(
        &self,
        rel_query: &str,
        opts: &TagResolveOpts,
    ) -> Result<Option<ResolvedTag>> {
        tags::resolve_or_induce_tag(self, rel_query, opts).await
    }

    /// Run incremental watermark catch-up across all existing relation tags in this namespace.
    pub async fn assign_all_tags(&self, threshold_override: Option<f32>) -> Result<usize> {
        tags::assign_all_tags(self, threshold_override).await
    }

    /// Bottom-up relation clustering & tag induction from stored `node_vec` relation embeddings.
    pub async fn cluster_and_induce_relations(
        &self,
        opts: &ClusterInduceOpts,
    ) -> Result<ClusterInduceReport> {
        tags::cluster_and_induce_relations(self, opts).await
    }

    /// Discover and judge-verify `variant_of` / `alias_of` links between existing `topic` nodes.
    /// Degraded-safe when no judge is configured (writes 0 edges, sets `skipped_no_judge = true`).
    pub async fn link_entity_variants(&self, opts: &VariantLinkOpts) -> Result<VariantLinkReport> {
        variants::link_entity_variants(self, opts).await
    }

    /// Tag-aware `shared_targets` across all relations assigned to `label_id` (respecting `flipped`).
    pub async fn shared_targets_for_tag(
        &self,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
    ) -> Result<Vec<SharedTargetGroup>> {
        self.shared_targets_for_tag_as_of(label_id, label_name, query_flipped, None).await
    }

    /// Bi-temporal tag-aware `shared_targets` at `as_of` (`None` = active at `now`).
    pub async fn shared_targets_for_tag_as_of(
        &self,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<SharedTargetGroup>> {
        self.store
            .shared_targets_for_tag_as_of(&self.namespace, label_id, label_name, query_flipped, as_of)
            .await
    }

    /// Tag-aware `relation_counts` across all relations assigned to `label_id` (respecting `flipped`).
    pub async fn relation_counts_for_tag(
        &self,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
    ) -> Result<(Option<RelationCount>, Vec<RelationCount>)> {
        self.relation_counts_for_tag_as_of(label_id, label_name, query_flipped, None).await
    }

    /// Bi-temporal tag-aware `relation_counts` at `as_of` (`None` = active at `now`).
    pub async fn relation_counts_for_tag_as_of(
        &self,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<(Option<RelationCount>, Vec<RelationCount>)> {
        self.store
            .relation_counts_for_tag_as_of(&self.namespace, label_id, label_name, query_flipped, as_of)
            .await
    }

    /// Tag-aware `nodes_missing_relation` across all relations assigned to `label_id` (respecting `flipped`).
    pub async fn nodes_missing_relation_for_tag(
        &self,
        kind: Option<&str>,
        label_id: &str,
        outgoing: bool,
        query_flipped: bool,
    ) -> Result<Vec<Node>> {
        self.nodes_missing_relation_for_tag_as_of(kind, label_id, outgoing, query_flipped, None).await
    }

    /// Bi-temporal tag-aware `nodes_missing_relation` at `as_of` (`None` = active at `now`).
    pub async fn nodes_missing_relation_for_tag_as_of(
        &self,
        kind: Option<&str>,
        label_id: &str,
        outgoing: bool,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<Node>> {
        self.store
            .nodes_missing_relation_for_tag_as_of(
                &self.namespace,
                kind,
                label_id,
                outgoing,
                query_flipped,
                as_of,
            )
            .await
    }

    /// P3: grade a reasoning chain (ordered node ids) on the 4-level legend.
    pub async fn grade_path(&self, path: &[String], opts: ReasonOpts) -> Result<Answer> {
        let j = self.judge.as_ref().ok_or(Error::NoJudge)?;
        reason::grade_path(self.store.as_ref(), j.as_ref(), &self.namespace, path, &opts).await
    }

    /// P4: judge whether two edges contradict. A gated yes writes a
    /// `contradiction` row (returned id) and deletes nothing.
    pub async fn contradict(&self, edge_a: &str, edge_b: &str, opts: ReasonOpts) -> Result<(Answer, Option<String>)> {
        let j = self.judge.as_ref().ok_or(Error::NoJudge)?;
        reason::contradict(self.store.as_ref(), j.as_ref(), &self.namespace, edge_a, edge_b, &opts).await
    }

    /// P4 batched: evaluate multiple `(edge_a, edge_b)` pairs in C1-batched Kev `noul` passes
    /// respecting `JudgeCaps.max_questions` and `state_budget`. Non-overlapping bi-temporal
    /// intervals resolve to `false` with zero judge calls.
    pub async fn contradict_batch(
        &self,
        pairs: &[(String, String)],
        opts: ReasonOpts,
    ) -> Result<Vec<(String, String, Answer, Option<String>)>> {
        let j = self.judge.as_ref().ok_or(Error::NoJudge)?;
        reason::contradict_batch(self.store.as_ref(), j.as_ref(), &self.namespace, pairs, &opts).await
    }

    /// Create a relation node (free-text meaning, D19). **No judge call**
    /// (D20 superseded, Manage MD1): canonicalization/merging is removed;
    /// near-line tag assignment (Manage P2) organizes relations instead.
    /// Returns the relation node id to reference from edges.
    pub async fn relation(&self, label: &str, body: &str) -> Result<String> {
        self.add_node(Node::new("relation", label, body)).await
    }

    /// Graph in — the core never invents nodes. Returns the (minted) id.
    /// With an embedder configured, the node is embedded **before** touching
    /// SQLite and inserted together with its `node_vec` row in one transaction.
    pub async fn add_node(&self, node: Node) -> Result<String> {
        let mut ids = self.add_nodes(vec![node]).await?;
        Ok(ids.remove(0))
    }

    /// Batch insert with **one batched embed call** (D32: never one node per
    /// request). Embeddings are computed first; nodes and vectors are then
    /// persisted atomically in a single SQLite transaction so a failed embed
    /// or constraint violation never leaves orphan unembedded nodes behind.
    pub async fn add_nodes(&self, nodes: Vec<Node>) -> Result<Vec<String>> {
        if nodes.is_empty() {
            return Ok(Vec::new());
        }
        for n in &nodes {
            if let Some(p) = &n.props {
                model::validate_props_object(p)?;
            }
        }
        let items: Vec<(Node, Option<Vec<f32>>)> = if let Some(e) = &self.embedder {
            let texts: Vec<String> = nodes
                .iter()
                .map(|n| self.embed_node_text(&n.label, &n.body))
                .collect();
            let vectors = e.embed(&texts).await?;
            if vectors.len() != nodes.len() {
                return Err(Error::Embed(format!(
                    "embedder returned {} vectors for {} nodes",
                    vectors.len(),
                    nodes.len()
                )));
            }
            nodes.into_iter().zip(vectors.into_iter().map(Some)).collect()
        } else {
            nodes.into_iter().map(|n| (n, None)).collect()
        };
        self.store.add_nodes_with_vectors(&self.namespace, items).await
    }

    /// Atomic batch insert using pre-computed vectors (avoids double-embedding when
    /// callers such as semantic deduplication already embedded the batch).
    pub async fn add_nodes_preembedded(&self, items: Vec<(Node, Option<Vec<f32>>)>) -> Result<Vec<String>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        self.store.add_nodes_with_vectors(&self.namespace, items).await
    }

    pub async fn add_edge(&self, edge: Edge) -> Result<String> {
        self.store.add_edge(&self.namespace, edge).await
    }

    /// Update fields or RFC 7396 merge-patch `edge.props` on an existing edge (Schema v10).
    pub async fn update_edge(&self, id: &str, u: &EdgeUpdate) -> Result<bool> {
        self.store.update_edge(&self.namespace, id, u).await
    }

    /// Structured, paginated query over alias-resolved edges with optional `edge.props`
    /// predicates (Schema v10).
    pub async fn query_edges(&self, filter: &EdgeFilter) -> Result<Vec<ResolvedEdgeRow>> {
        self.store.query_edges(&self.namespace, filter).await
    }

    /// Record a reversible content-node alias (`alias_id -> canonical_id`, Schema v10).
    pub async fn alias_node(
        &self,
        alias_id: &str,
        canonical_id: &str,
        source_id: Option<&str>,
        judge_p: Option<f64>,
        decision_id: Option<&str>,
    ) -> Result<()> {
        self.store
            .alias_node(
                &self.namespace,
                alias_id,
                canonical_id,
                source_id,
                judge_p,
                decision_id,
            )
            .await
    }

    /// Reverse a content-node alias without losing any underlying nodes, edges, or mentions.
    pub async fn unalias_node(&self, alias_id: &str) -> Result<bool> {
        self.store.unalias_node(&self.namespace, alias_id).await
    }

    /// List content-node aliases in this namespace (optionally scoped to one `canonical_id`).
    pub async fn list_node_aliases(&self, canonical_id: Option<&str>) -> Result<Vec<NodeAliasRow>> {
        self.store
            .list_node_aliases(&self.namespace, canonical_id)
            .await
    }

    /// Resolve a node ID through `node_alias` to its canonical ID.
    pub async fn resolve_canonical_node_id(&self, id: &str) -> Result<String> {
        self.store
            .resolve_canonical_node_id(&self.namespace, id)
            .await
    }

    /// Record a source document (idempotent by payload sha256) for provenance.
    pub async fn add_source(&self, uri: &str, mime: Option<&str>, payload: &str) -> Result<String> {
        self.store.add_source(uri, mime, payload).await
    }

    /// Deterministically synchronize a structured versioned source snapshot at
    /// `effective_at` (0 LLM, 0 Judge): reuses unchanged nodes with 0 embedder calls,
    /// updates props-only changes with 0 embedder calls, carries forward unchanged
    /// edges, bi-temporally supersedes removed/changed sole-source edges with
    /// `valid_until = effective_at`, and returns a structured [`DiffReport`].
    pub async fn diff_upsert_source(&self, input: SourceVersionInput) -> Result<DiffReport> {
        diff::diff_upsert_source(self, input).await
    }

    /// Check whether an identical source payload (`sha256`) was already ingested
    /// into this namespace. Returns `Some(source_id)` if already present.
    pub async fn find_source_in_namespace(&self, payload: &str) -> Result<Option<String>> {
        self.store.find_source_in_namespace(&self.namespace, payload).await
    }

    /// Check whether an active (`confirmed` or `proposed`) edge with normalized
    /// relation label already exists from `src` to `dst` in this namespace.
    pub async fn has_active_edge(&self, src: &str, rel_label: &str, dst: &str) -> Result<bool> {
        self.store.has_active_edge(&self.namespace, src, rel_label, dst).await
    }

    /// Link a node to its exact character span in a `source` (provenance, I7).
    pub async fn add_mention(&self, node_id: &str, source_id: &str, char_start: i64, char_end: i64) -> Result<String> {
        self.store.add_mention(node_id, source_id, char_start, char_end).await
    }

    /// Find an existing `relation` node by normalized label (and optionally
    /// normalized body so distinct relation definitions do not collide).
    pub async fn find_relation(&self, label: &str, body: Option<&str>) -> Result<Option<String>> {
        self.store.find_relation_node(&self.namespace, label, body).await
    }

    /// Find an existing content node (excluding `relation`/`label`) by
    /// case-insensitive trimmed label in the current namespace.
    pub async fn find_entity(&self, label: &str, preferred_kind: Option<&str>) -> Result<Option<String>> {
        self.store.find_content_node_by_label(&self.namespace, label, preferred_kind).await
    }

    /// Update fields; with an embedder configured a new embedding is computed
    /// **only** when `label` or `body` actually changes (`new != existing`), and
    /// persisted with the row update in a single transaction (v0.11 staleness rule).
    /// Updating `props`, `slug`, or `kind` alone triggers 0 embedder calls and 0 FTS writes.
    pub async fn update_node(&self, id: &str, update: NodeUpdate) -> Result<()> {
        let existing = self
            .store
            .get_node(&self.namespace, id)
            .await?
            .ok_or_else(|| Error::Other(format!("update_node: node {id} not found")))?;

        let label_changed = update.label.as_deref().is_some_and(|l| l != existing.label);
        let body_changed = update.body.as_deref().is_some_and(|b| b != existing.body);

        let embedding = if label_changed || body_changed {
            if let Some(e) = &self.embedder {
                let label = update.label.as_deref().unwrap_or(&existing.label);
                let body = update.body.as_deref().unwrap_or(&existing.body);
                let mut vs = e.embed(&[self.embed_node_text(label, body)]).await?;
                if vs.len() != 1 {
                    return Err(Error::Embed(format!(
                        "embedder returned {} vectors for 1 updated node",
                        vs.len()
                    )));
                }
                Some(vs.remove(0))
            } else {
                None
            }
        } else {
            None
        };

        let changed = self
            .store
            .update_node_with_vector(&self.namespace, id, &update, embedding.as_deref())
            .await?;
        if !changed {
            return Err(Error::Other(format!("update_node: node {id} not found")));
        }
        Ok(())
    }

    /// Direct lookup of an active (non-soft-deleted) node by slug in the current namespace (Schema v9).
    pub async fn get_node_by_slug(&self, slug: &str) -> Result<Option<Node>> {
        self.store.get_node_by_slug(&self.namespace, slug).await
    }

    /// Bi-temporal point-in-time node lookup (`as_of` valid time × `known_at` system time, Schema v10).
    pub async fn get_node_at(
        &self,
        id: &str,
        as_of: Option<&str>,
        known_at: Option<&str>,
    ) -> Result<Option<Node>> {
        self.store
            .get_node_at(&self.namespace, id, as_of, known_at)
            .await
    }

    /// Complete append-only transaction-time version history of a node (Schema v10).
    pub async fn node_history(&self, id: &str) -> Result<Vec<NodeVersion>> {
        self.store.node_history(&self.namespace, id).await
    }

    /// Complete append-only transaction-time revision history of an edge (Schema v10).
    pub async fn edge_history(&self, edge_id: &str) -> Result<Vec<EdgeHistoryRow>> {
        self.store.edge_history(&self.namespace, edge_id).await
    }

    /// Structured, paginated node query supporting `kind`/`kinds`, `layers`, `slug_prefix`,
    /// `include_deleted`, and parameterized `node.props` predicates (Schema v8/v9).
    pub async fn query_nodes(&self, filter: &NodeFilter) -> Result<Vec<Node>> {
        self.store.query_nodes(&self.namespace, filter).await
    }

    /// Exact row count matching a [`NodeFilter`] (ignoring `limit`/`offset`/`order_by`).
    pub async fn count_nodes(&self, filter: &NodeFilter) -> Result<usize> {
        self.store.count_nodes(&self.namespace, filter).await
    }

    pub async fn delete_node(&self, id: &str) -> Result<()> {
        self.store.delete_node(&self.namespace, id).await
    }

    /// Soft-delete an active node (`deleted_at = now`), removing it from active search/vectors
    /// while preserving its row and slug for Undo/Restore (Schema v9).
    pub async fn soft_delete_node(&self, id: &str) -> Result<bool> {
        self.store.soft_delete_node(&self.namespace, id).await
    }

    /// Restore a soft-deleted node (`deleted_at = NULL`). If an embedder is configured,
    /// re-embeds the restored node so semantic recall stays immediately synchronized.
    pub async fn restore_node(&self, id: &str) -> Result<RestoreOutcome> {
        let outcome = self.store.restore_node(&self.namespace, id).await?;
        if outcome.restored {
            if let Some(e) = &self.embedder {
                if let Some(node) = self.store.get_node(&self.namespace, id).await? {
                    let text = self.embed_node_text(&node.label, &node.body);
                    let mut vs = e.embed(&[text]).await?;
                    if vs.len() == 1 {
                        self.store
                            .upsert_vector(&self.namespace, id, &vs.remove(0))
                            .await?;
                    }
                }
            }
        }
        Ok(outcome)
    }

    /// Execute multiple graph mutations atomically in one transaction (full rollback on any error).
    /// When an embedder is configured, any restored nodes that were not already embedded by an
    /// accompanying `UpdateNode` in the same batch are re-embedded automatically after commit.
    pub async fn apply_batch(&self, ops: Vec<BatchOp>) -> Result<BatchReport> {
        let already_embedded: std::collections::HashSet<String> = ops
            .iter()
            .filter_map(|op| match op {
                BatchOp::UpdateNode {
                    id,
                    embedding: Some(_),
                    ..
                } => Some(id.clone()),
                _ => None,
            })
            .collect();
        let report = self.store.apply_batch(&self.namespace, ops).await?;
        if let Some(e) = &self.embedder {
            let need_reembed: Vec<String> = report
                .restored_node_ids
                .iter()
                .filter(|id| !already_embedded.contains(*id))
                .cloned()
                .collect();
            if !need_reembed.is_empty() {
                let nodes = self.store.nodes_by_ids(&self.namespace, &need_reembed).await?;
                let active: Vec<Node> = nodes
                    .into_iter()
                    .filter(|n| n.deleted_at.is_none() && n.id.is_some())
                    .collect();
                if !active.is_empty() {
                    let texts: Vec<String> = active
                        .iter()
                        .map(|n| self.embed_node_text(&n.label, &n.body))
                        .collect();
                    let vecs = e.embed(&texts).await?;
                    if vecs.len() == active.len() {
                        for (n, v) in active.into_iter().zip(vecs) {
                            if let Some(id) = n.id {
                                self.store.upsert_vector(&self.namespace, &id, &v).await?;
                            }
                        }
                    }
                }
            }
        }
        Ok(report)
    }

    /// Explicitly review an edge (confirm / reject / supersede) with an optional reason.
    pub async fn review_edge(&self, id: &str, status: EdgeStatus, reason: Option<&str>) -> Result<bool> {
        self.store.review_edge(&self.namespace, id, status, reason).await
    }

    /// Mark `old_edge_id` as `superseded` by `new_edge_id` without deleting history.
    pub async fn supersede_edge(&self, old_edge_id: &str, new_edge_id: &str, reason: Option<&str>) -> Result<()> {
        self.store.supersede_edge(&self.namespace, old_edge_id, new_edge_id, reason).await
    }

    /// Resolve a recorded contradiction: keep `winner_edge_id` (and supersede/reject the
    /// other edge) or pass `None` to dismiss the conflict while keeping both edges.
    pub async fn resolve_contradiction(
        &self,
        contradiction_id: &str,
        winner_edge_id: Option<&str>,
        loser_status: EdgeStatus,
        reason: Option<&str>,
    ) -> Result<(String, String)> {
        self.store
            .resolve_contradiction(&self.namespace, contradiction_id, winner_edge_id, loser_status, reason)
            .await
    }

    /// Hybrid recall embeds the query (one call) and fuses both arms with
    /// RRF; text-only pays no embedding round-trip; semantic-only skips FTS.
    pub async fn recall(&self, query: &str, opts: RecallOpts) -> Result<Vec<Hit>> {
        let vec = match opts.mode {
            RecallMode::TextOnly => None,
            _ => {
                let e = self.embedder.as_ref().ok_or(Error::NoEmbedder)?;
                Some(e.embed(&[query.to_string()]).await?.remove(0))
            }
        };
        self.store.recall(&self.namespace, query, vec.as_deref(), &opts).await
    }

    /// k-hop expansion, depth-ordered, `confirmed` edges only by default;
    /// inverse-aware with `follow_inverses(true)` (D24/D25).
    pub async fn expand(&self, opts: ExpandOpts) -> Result<Subgraph> {
        self.expand_with(opts, Decay::default()).await
    }

    pub async fn expand_with(&self, mut opts: ExpandOpts, decay: Decay) -> Result<Subgraph> {
        if !opts.include_proposed && !opts.strict_confirmed && opts.min_tentative_p.is_none() {
            opts.min_tentative_p = self.default_min_tentative_p();
        }
        self.store.expand(&self.namespace, &opts, &decay).await
    }

    /// HippoRAG-inspired Personalized PageRank (PPR) with local Node Specificity
    /// over confirmed (plus tentative when enabled) edges in this namespace (`< 2 ms` in-memory on ~1K nodes).
    pub async fn ppr(&self, opts: PprOpts) -> Result<PprResult> {
        self.ppr_with(opts, Decay::default()).await
    }

    pub async fn ppr_with(&self, mut opts: PprOpts, decay: Decay) -> Result<PprResult> {
        if !opts.include_proposed && !opts.strict_confirmed && opts.min_tentative_p.is_none() {
            opts.min_tentative_p = self.default_min_tentative_p();
        }
        self.store.ppr_rank(&self.namespace, &opts, &decay).await
    }

    /// Find nearest existing content nodes by exact cosine similarity against `node_vec`.
    pub async fn nearest_content_nodes(
        &self,
        query_vec: &[f32],
        limit: usize,
        min_cosine: f32,
    ) -> Result<Vec<(String, String, String, f32)>> {
        self.store
            .nearest_content_nodes(&self.namespace, query_vec, limit, min_cosine)
            .await
    }
}

pub struct Builder {
    path: Option<PathBuf>,
    postgres_url: Option<String>,
    store: Option<Arc<dyn GraphStore>>,
    app_store: Option<Arc<dyn AppStore>>,
    namespace: Option<String>,
    profile: Option<String>,
    embedder: Option<Arc<dyn Embedder>>,
    judge: Option<Arc<dyn Judge>>,
    config: Option<Config>,
    max_embed_chars: Option<usize>,
}

impl Builder {
    /// Base configuration (file/env). Explicit builder setters win (§9).
    pub fn config(mut self, config: Config) -> Self {
        self.config = Some(config);
        self
    }

    pub fn sqlite(mut self, path: impl Into<PathBuf>) -> Self {
        self.path = Some(path.into());
        self
    }

    /// Connect to a PostgreSQL + `pgvector` backend (`postgres://user:pass@host:5432/db`).
    /// Requires Cargo feature `postgres`. Automatically wires both `GraphStore` and `AppStore`.
    #[cfg(feature = "postgres")]
    pub fn postgres(mut self, dsn: impl Into<String>) -> Self {
        self.postgres_url = Some(dsn.into());
        self
    }

    /// Plug in an explicit `GraphStore` backend (e.g. a custom store, future `PostgresStore`,
    /// or pre-opened `SqliteStore`). Takes precedence over `.sqlite(...)` / `EPISTIA_SQLITE`.
    pub fn store(mut self, store: Arc<dyn GraphStore>) -> Self {
        self.store = Some(store);
        self
    }

    /// Plug in an explicit `AppStore` backend (e.g. a future `PostgresStore` implementing
    /// both `GraphStore` and `AppStore`). Automatically wired when using `.sqlite(...)`.
    pub fn app_store(mut self, store: Arc<dyn AppStore>) -> Self {
        self.app_store = Some(store);
        self
    }

    pub fn namespace(mut self, namespace: impl Into<String>) -> Self {
        self.namespace = Some(namespace.into());
        self
    }

    /// Select a named hybrid profile (`cloud`, `local`, etc.), overriding `<db>.yaml` and `EPISTIA_PROFILE`.
    pub fn profile(mut self, profile: impl Into<String>) -> Self {
        let trimmed = profile.into().trim().to_string();
        if !trimmed.is_empty() {
            self.profile = Some(trimmed);
        }
        self
    }

    /// Configure the embedder. At build time the D17 meta guards run and
    /// `node_vec` is created lazily at the embedder's dimension.
    pub fn embedder(mut self, embedder: impl Embedder + 'static) -> Self {
        self.embedder = Some(Arc::new(embedder));
        self
    }

    /// Configure the judge. Capabilities are discovered lazily at first use
    /// (D30) and cached — building does not probe.
    pub fn judge(mut self, judge: impl Judge + 'static) -> Self {
        self.judge = Some(Arc::new(judge));
        self
    }

    /// Override the safe character limit for `embed_text_capped` (`0` disables truncation).
    pub fn max_embed_chars(mut self, max_chars: usize) -> Self {
        self.max_embed_chars = Some(max_chars);
        self
    }

    pub async fn build(self) -> Result<Epistia> {
        let mut cfg = self.config.unwrap_or_default();
        let explicit_pg = self.postgres_url.clone();
        let path_opt = self.path.or_else(|| cfg.sqlite_path());
        // D46 precedence: process config < db sidecar < environment < builder.
        // The sidecar belongs to the db: any client opening the file discovers
        // its providers automatically. Env is applied after the merge.
        if let Some(ref path) = path_opt {
            if path.to_string_lossy() != ":memory:" {
                if let Some(side) = Config::sidecar_for(path)? {
                    cfg.merge(side);
                }
            }
        }
        cfg.apply_env(std::env::vars());
        let pg_url = explicit_pg.or_else(|| cfg.postgres_url());
        let path_opt = path_opt.or_else(|| cfg.sqlite_path());
        if self.store.is_none() && pg_url.is_none() && path_opt.is_none() {
            return Err(Error::Other(
                "builder: no store, sqlite path, or postgres URL set (builder, epistia.yaml/toml, EPISTIA_SQLITE, or EPISTIA_POSTGRES)".into(),
            ));
        }
        if let Some(p) = self.profile {
            cfg.profile = Some(p);
        }
        let namespace = self
            .namespace
            .or_else(|| cfg.store.namespace.clone())
            .unwrap_or_else(|| "default".to_string());
        let embedder: Option<Arc<dyn Embedder>> = match self.embedder {
            Some(e) => Some(e),
            None => cfg.build_embedder()?.map(Arc::from),
        };
        let (store, app_store): (Arc<dyn GraphStore>, Option<Arc<dyn AppStore>>) = match self.store
        {
            Some(s) => (s, self.app_store),
            None => {
                if let Some(dsn) = pg_url {
                    #[cfg(feature = "postgres")]
                    {
                        let pg = Arc::new(store::PostgresStore::connect(&dsn).await?);
                        let app: Arc<dyn AppStore> = self
                            .app_store
                            .unwrap_or_else(|| pg.clone() as Arc<dyn AppStore>);
                        (pg as Arc<dyn GraphStore>, Some(app))
                    }
                    #[cfg(not(feature = "postgres"))]
                    {
                        let _ = dsn;
                        return Err(Error::Config(
                            "PostgreSQL store configured, but `epistia` was compiled without the `postgres` Cargo feature".into(),
                        ));
                    }
                } else {
                    let path = path_opt.expect("checked above");
                    let sqlite = if path.to_string_lossy() == ":memory:" {
                        Arc::new(SqliteStore::open_in_memory()?)
                    } else {
                        Arc::new(SqliteStore::open(&path)?)
                    };
                    let app: Arc<dyn AppStore> = self
                        .app_store
                        .unwrap_or_else(|| sqlite.clone() as Arc<dyn AppStore>);
                    (sqlite as Arc<dyn GraphStore>, Some(app))
                }
            }
        };
        if let Some(e) = &embedder {
            store.set_embedder(e.model(), e.dim()).await?;
        }

        let wrap_persisting = |j: Arc<dyn Judge>, cached: Option<JudgeCaps>, cap: Option<usize>| -> Arc<dyn Judge> {
            if let Some(mut c) = cached {
                if let Some(limit) = cap {
                    c.max_state_bytes = c.max_state_bytes.min(limit);
                }
                j.seed_caps(c);
            }
            Arc::new(PersistingJudge {
                inner: j,
                store: store.clone(),
                max_state_bytes_cap: cap,
            }) as Arc<dyn Judge>
        };

        let (judge, effective_judge_cfg) = match self.judge {
            Some(j) => {
                let cap = cfg.judge.as_ref().and_then(|jc| jc.max_state_bytes);
                let cached = store.judge_caps(j.model()).await.ok().flatten();
                (Some(wrap_persisting(j, cached, cap)), cfg.judge.clone())
            }
            None => {
                let (primary_leg, fallback_leg, cooldown) = cfg.build_judge_legs()?;
                match primary_leg {
                    None => (None, cfg.judge.clone()),
                    Some((p_judge, p_cfg)) => {
                        let p_arc: Arc<dyn Judge> = Arc::from(p_judge);
                        let p_cached = store.judge_caps(p_arc.model()).await.ok().flatten();
                        let p_wrapped = wrap_persisting(p_arc, p_cached, p_cfg.max_state_bytes);
                        let combined = if let Some((f_judge, f_cfg)) = fallback_leg {
                            let f_arc: Arc<dyn Judge> = Arc::from(f_judge);
                            let f_cached = store.judge_caps(f_arc.model()).await.ok().flatten();
                            let f_wrapped =
                                wrap_persisting(f_arc, f_cached, f_cfg.max_state_bytes);
                            Arc::new(FallbackJudge::new(p_wrapped, f_wrapped, cooldown))
                                as Arc<dyn Judge>
                        } else {
                            p_wrapped
                        };
                        (Some(combined), Some(p_cfg))
                    }
                }
            }
        };

        let default_margin = effective_judge_cfg
            .as_ref()
            .and_then(|j| j.default_margin)
            .or_else(|| cfg.judge.as_ref().and_then(|j| j.default_margin))
            .unwrap_or_else(|| ReasonOpts::default().margin)
            .clamp(0.0, 0.5);
        let default_tag_threshold = effective_judge_cfg
            .as_ref()
            .and_then(|j| j.tag_threshold)
            .or_else(|| cfg.judge.as_ref().and_then(|j| j.tag_threshold))
            .unwrap_or(DEFAULT_TAG_THRESHOLD)
            .clamp(0.5, 0.99);
        let include_tentative = effective_judge_cfg
            .as_ref()
            .and_then(|j| j.include_tentative)
            .or_else(|| cfg.judge.as_ref().and_then(|j| j.include_tentative))
            .unwrap_or(true);
        let min_tentative_p = effective_judge_cfg
            .as_ref()
            .and_then(|j| j.min_tentative_p)
            .or_else(|| cfg.judge.as_ref().and_then(|j| j.min_tentative_p))
            .unwrap_or(DEFAULT_MIN_TENTATIVE_P)
            .clamp(0.30, 0.95);
        let corroboration_alpha = effective_judge_cfg
            .as_ref()
            .and_then(|j| j.corroboration_alpha)
            .or_else(|| cfg.judge.as_ref().and_then(|j| j.corroboration_alpha))
            .unwrap_or(DEFAULT_CORROBORATION_ALPHA)
            .clamp(0.0, 1.0);
        let active_profile = cfg.effective_profile().map(str::to_string);
        let fallback_profile = cfg.effective_fallback_profile().map(str::to_string);
        let available_profiles = cfg.available_profiles();
        let max_embed_chars = self
            .max_embed_chars
            .or_else(|| cfg.embedder.as_ref().and_then(|e| e.max_chars))
            .unwrap_or(DEFAULT_MAX_EMBED_CHARS);

        Ok(Epistia {
            store,
            app_store,
            embedder,
            judge,
            namespace,
            default_margin,
            default_tag_threshold,
            include_tentative,
            min_tentative_p,
            corroboration_alpha,
            active_profile,
            fallback_profile,
            available_profiles,
            max_embed_chars,
        })
    }
}

/// Wraps any `Judge` so discovered `JudgeCaps` are cached in the store's
/// `meta` table (keyed by model name) and reused across process restarts,
/// while honouring any deployment-level `max_state_bytes` cap from config.
struct PersistingJudge {
    inner: Arc<dyn Judge>,
    store: Arc<dyn GraphStore>,
    max_state_bytes_cap: Option<usize>,
}

impl PersistingJudge {
    fn apply_cap(&self, mut caps: JudgeCaps) -> JudgeCaps {
        if let Some(cap) = self.max_state_bytes_cap {
            caps.max_state_bytes = caps.max_state_bytes.min(cap);
        }
        caps
    }
}

#[async_trait::async_trait]
impl Judge for PersistingJudge {
    fn model(&self) -> &str {
        self.inner.model()
    }

    async fn caps(&self) -> Result<JudgeCaps> {
        if let Ok(Some(cached)) = self.store.judge_caps(self.inner.model()).await {
            let effective = self.apply_cap(cached);
            self.inner.seed_caps(effective.clone());
            return Ok(effective);
        }
        let discovered = self.inner.caps().await?;
        let _ = self.store.set_judge_caps(self.inner.model(), &discovered).await;
        let effective = self.apply_cap(discovered);
        self.inner.seed_caps(effective.clone());
        Ok(effective)
    }

    fn seed_caps(&self, caps: JudgeCaps) {
        let store = Arc::clone(&self.store);
        let model = self.inner.model().to_string();
        let caps_copy = caps.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let _ = store.set_judge_caps(&model, &caps_copy).await;
            });
        }
        self.inner.seed_caps(self.apply_cap(caps));
    }

    async fn ask(
        &self,
        state: &serde_json::Value,
        questions: &Questions,
        opts: &ReasonOpts,
    ) -> Result<Judgement> {
        // Ensure cached caps are seeded before the first call, or persisted
        // after discovery completes.
        let _ = self.caps().await?;
        self.inner.ask(state, questions, opts).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn facade_roundtrip() {
        let c = Epistia::builder().sqlite(":memory:").namespace("project-a").build().await.unwrap();
        let mimir = c.add_node(Node::new("entity", "Mimir", "PostgreSQL server").slug("mimir")).await.unwrap();
        let sindri = c.add_node(Node::new("entity", "Sindri", "Development VM")).await.unwrap();
        let rel = c.add_node(Node::new("relation", "runs on", "The subject is hosted and executed on the object machine.")).await.unwrap();
        c.add_edge(Edge::proposed(&sindri, &rel, &mimir)).await.unwrap();
        let hits = c.recall("postgresql", RecallOpts::text_only(10)).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, mimir);
        assert_eq!(c.namespace(), "project-a");
    }

    #[tokio::test]
    async fn hybrid_requires_embedder() {
        let c = Epistia::open(":memory:").unwrap();
        assert!(matches!(c.recall("x", RecallOpts::hybrid(10)).await, Err(Error::NoEmbedder)));
        assert!(matches!(c.recall("x", RecallOpts::semantic_only(10)).await, Err(Error::NoEmbedder)));
        // text still works with no providers (D18)
        c.add_node(Node::new("entity", "Mimir", "database")).await.unwrap();
        assert_eq!(c.recall("mimir", RecallOpts::text_only(10)).await.unwrap().len(), 1);
    }
}
