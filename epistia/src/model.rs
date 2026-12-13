//! Graph and search value types. Ids are UUIDv7 (D42); `slug` is a nullable
//! human label, unique per namespace. Edges reference ids, never slugs.

/// Default layer name for nodes and edges when no explicit overlay layer is set.
pub const DEFAULT_LAYER: &str = "base";

/// Validate and normalize a layer name (1..=64 ASCII lowercase letters, digits, `-`, or `_`).
pub fn normalize_layer_name(raw: &str) -> crate::error::Result<String> {
    let name = raw.trim().to_ascii_lowercase();
    if name.is_empty()
        || name.len() > 64
        || !name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
    {
        return Err(crate::error::Error::Other(format!(
            "invalid layer name '{raw}': must be 1–64 chars of [a-z0-9_-]"
        )));
    }
    Ok(name)
}

/// Coarse structural role for a node's `kind`.
///
/// Epistia avoids a brittle fixed domain ontology (`entity` vs `concept`, `fact` vs `claim`):
/// structurally, the core only distinguishes system metanodes (`relation`, `label`) and
/// three content roles:
/// - `"topic"`: any subject, system, framework, person, server, algorithm, benchmark, or idea
///   (covers `"topic"`, legacy `"entity"`, `"concept"`, `"event"`, and any custom domain kind).
/// - `"claim"`: standalone assertions, empirical results, measurements, hypotheses, or limitations
///   (covers `"claim"` and legacy `"fact"`).
/// - `"document"`: explicit source artifacts, papers, tables, or sections.
pub fn structural_role(kind: &str) -> &'static str {
    match kind.trim().to_ascii_lowercase().as_str() {
        "relation" => "relation",
        "label" => "label",
        "summary" => "summary",
        "claim" | "fact" => "claim",
        "document" => "document",
        _ => "topic",
    }
}

/// Check whether `node_kind` satisfies a structural/legacy `filter`:
/// - Subject filters (`"topic"`, `"entity"`, `"concept"`, `"event"`) match the full `"topic"` role,
///   preventing silent recall drops when different extractors label the same system `entity` vs `concept`.
/// - Statement filters (`"claim"`, `"fact"`) match the full `"claim"` role.
/// - `"document"`, `"relation"`, `"label"`, or any custom domain kind match case-insensitively.
pub fn kind_matches_filter(node_kind: &str, filter: &str) -> bool {
    let f = filter.trim().to_ascii_lowercase();
    match f.as_str() {
        "topic" | "entity" | "concept" | "event" => structural_role(node_kind) == "topic",
        "claim" | "fact" => structural_role(node_kind) == "claim",
        _ => node_kind.trim().eq_ignore_ascii_case(&f),
    }
}

/// Validate that a `node.props` JSON value is a JSON Object (`{...}`).
pub fn validate_props_object(props: &serde_json::Value) -> crate::error::Result<()> {
    if props.is_object() {
        Ok(())
    } else {
        Err(crate::error::Error::Other(
            "node.props must be a JSON object ({...})".to_string(),
        ))
    }
}

/// Validate a dot-separated property path (`[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*`) and return
/// a safe SQLite JSON1 path (`$.a.b` or `$."a-b"`) immune to SQL/JSON-path injection.
pub fn validate_prop_path(path: &str) -> crate::error::Result<String> {
    let raw = path.trim();
    let trimmed = raw
        .strip_prefix("$.")
        .or_else(|| raw.strip_prefix('$'))
        .unwrap_or(raw);
    if trimmed.is_empty() || trimmed.len() > 128 {
        return Err(crate::error::Error::Other(format!(
            "invalid property path '{path}': must be 1–128 chars"
        )));
    }
    let mut out = String::from("$");
    for seg in trimmed.split('.') {
        if seg.is_empty()
            || !seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(crate::error::Error::Other(format!(
                "invalid property path '{path}': segments must match [A-Za-z0-9_-]+"
            )));
        }
        out.push('.');
        if seg.contains('-') {
            out.push('"');
            out.push_str(seg);
            out.push('"');
        } else {
            out.push_str(seg);
        }
    }
    Ok(out)
}

/// A unit of knowledge. The namespace is assigned by the store/caller context
/// (D26), not carried on the value. `layer` defaults to `"base"`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Node {
    /// `None` → the store mints a UUIDv7.
    pub id: Option<String>,
    pub kind: String,
    pub label: String,
    pub slug: Option<String>,
    pub body: String,
    /// Legacy/deprecated scalar prior (`1.0`). Epistemic certainty lives on
    /// `edge_evidence.judge_p` (per-source P1 entailment) and `edge.judge_p`
    /// (corroborated aggregate); do not confuse `node.confidence` with `judge_p`.
    pub confidence: f64,
    pub source_id: Option<String>,
    /// Overlay layer name within the namespace (default `"base"`).
    pub layer: String,
    /// Optional structured domain metadata JSON object (`{...}`), kept strictly
    /// outside FTS5 and embeddings (Schema v8).
    pub props: Option<serde_json::Value>,
    /// Optional ISO-8601 UTC soft-delete timestamp (`None` = active; Schema v9).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deleted_at: Option<String>,
    /// Optional real-world validity start (ISO-8601, normalized to 24-char UTC; `None` = unbounded; Schema v10).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<String>,
    /// Optional real-world validity exclusive end (ISO-8601, normalized to 24-char UTC; `None` = still valid; Schema v10).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until: Option<String>,
}

impl Node {
    pub fn new(kind: impl Into<String>, label: impl Into<String>, body: impl Into<String>) -> Self {
        Self {
            id: None,
            kind: kind.into(),
            label: label.into(),
            slug: None,
            body: body.into(),
            confidence: 1.0,
            source_id: None,
            layer: DEFAULT_LAYER.to_string(),
            props: None,
            deleted_at: None,
            valid_from: None,
            valid_until: None,
        }
    }

    pub fn slug(mut self, slug: impl Into<String>) -> Self {
        self.slug = Some(slug.into());
        self
    }

    pub fn id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    pub fn source_id(mut self, source_id: impl Into<String>) -> Self {
        self.source_id = Some(source_id.into());
        self
    }

    pub fn layer(mut self, layer: impl Into<String>) -> Self {
        self.layer = layer.into();
        self
    }

    pub fn props(mut self, props: serde_json::Value) -> Self {
        self.props = Some(props);
        self
    }

    pub fn valid_from(mut self, ts: impl Into<String>) -> Self {
        self.valid_from = Some(ts.into());
        self
    }

    pub fn valid_until(mut self, ts: impl Into<String>) -> Self {
        self.valid_until = Some(ts.into());
        self
    }
}

/// One append-only transaction-time revision of a node (`node_version` + current `node` head, Schema v10).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct NodeVersion {
    pub id: String,
    pub node_id: String,
    pub namespace: String,
    pub version_num: i64,
    pub kind: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slug: Option<String>,
    pub body: String,
    pub layer: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub props: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deleted_at: Option<String>,
    pub tx_from: String,
    /// `None` for the current active head row; `Some(ts)` for closed historical versions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_until: Option<String>,
}

/// One append-only transaction-time revision of an edge (`edge_history` + current `edge` head, Schema v10).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EdgeHistoryRow {
    pub id: String,
    pub edge_id: String,
    pub namespace: String,
    pub version_num: i64,
    pub weight: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge_p: Option<f64>,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until: Option<String>,
    pub layer: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub props: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judged_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_at: Option<String>,
    pub tx_from: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_until: Option<String>,
}

/// A bounded provenance window sliced from `source.payload` around a `mention`
/// (Ingestion I11: give P1 entailment the real surrounding source text).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceSpan {
    pub source_id: String,
    pub uri: String,
    pub char_start: usize,
    pub char_end: usize,
    pub text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeStatus {
    /// Unjudged edge awaiting P1 entailment (`judge_p IS NULL`).
    Proposed,
    /// Judged by P1/corroboration, fell inside the uncertainty margin `(0.5 - m, 0.5 + m)`.
    Tentative,
    Confirmed,
    Rejected,
    /// Previously valid fact/decision replaced by a newer edge (preserved for history/audit).
    Superseded,
}

impl EdgeStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Proposed => "proposed",
            Self::Tentative => "tentative",
            Self::Confirmed => "confirmed",
            Self::Rejected => "rejected",
            Self::Superseded => "superseded",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "proposed" => Some(Self::Proposed),
            "tentative" => Some(Self::Tentative),
            "confirmed" => Some(Self::Confirmed),
            "rejected" => Some(Self::Rejected),
            "superseded" => Some(Self::Superseded),
            _ => None,
        }
    }
}

/// Aggregated read/access statistics and age for a node (`node_usage` + `node.created_at`).
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct NodeUsage {
    pub use_count: i64,
    pub recall_hits: i64,
    pub traversal_visits: i64,
    pub judge_inclusions: i64,
    pub tag_selections: i64,
    pub first_used_at: Option<String>,
    pub last_used_at: Option<String>,
    pub created_at: String,
    pub age_days: f64,
}

/// Aggregated read/access statistics and age for an edge (`edge_usage` + `edge.created_at`).
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct EdgeUsage {
    pub use_count: i64,
    pub traversal_visits: i64,
    pub judge_inclusions: i64,
    pub first_used_at: Option<String>,
    pub last_used_at: Option<String>,
    pub created_at: String,
    pub age_days: f64,
}

/// Deterministic SQL result for targets shared by ≥ 2 confirmed sources via a relation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SharedTargetGroup {
    pub target_id: String,
    pub target_label: String,
    pub relation: String,
    pub sources: Vec<(String, String)>,
}

/// Deterministic SQL edge counts per normalized relation label (confirmed edges only).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RelationCount {
    pub relation: String,
    pub edge_count: usize,
    pub distinct_sources: usize,
    pub distinct_targets: usize,
}

/// Deterministic graph & provenance connectivity check among a set of exact-matched entities.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EntityConnectivity {
    /// Confirmed direct edges linking any two nodes in the set (`"A --[rel]--> B"`).
    pub direct_confirmed_edges: Vec<String>,
    /// Source document URIs in which ≥ 2 of the matched nodes are jointly mentioned.
    pub shared_source_uris: Vec<String>,
}

/// A relation between two nodes; its meaning is a `relation` node (D19).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Edge {
    pub id: Option<String>,
    pub src: String,
    pub rel_id: String,
    pub dst: String,
    /// Explicit prior fallback used solely for unjudged `proposed` edges (`judge_p IS NULL`).
    /// Judged epistemic probability lives exclusively in `edge_evidence.judge_p` and `edge.judge_p`.
    pub weight: f64,
    pub status: EdgeStatus,
    pub evidence: Option<String>,
    /// Optional real-world validity start (ISO-8601, normalized to 24-char UTC on write; `None` = unbounded).
    pub valid_from: Option<String>,
    /// Optional real-world validity exclusive end (ISO-8601, normalized to 24-char UTC on write; `None` = still valid).
    pub valid_until: Option<String>,
    /// Overlay layer name within the namespace (default `"base"`). Edges may connect nodes across layers.
    pub layer: String,
    /// Optional structured JSON-object qualifiers (e.g. scope, dataset, metric, condition) (Schema v10).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub props: Option<serde_json::Value>,
}

impl Edge {
    pub fn proposed(src: impl Into<String>, rel_id: impl Into<String>, dst: impl Into<String>) -> Self {
        Self {
            id: None,
            src: src.into(),
            rel_id: rel_id.into(),
            dst: dst.into(),
            weight: 0.5,
            status: EdgeStatus::Proposed,
            evidence: None,
            valid_from: None,
            valid_until: None,
            layer: DEFAULT_LAYER.to_string(),
            props: None,
        }
    }

    pub fn valid_from(mut self, ts: impl Into<String>) -> Self {
        self.valid_from = Some(ts.into());
        self
    }

    pub fn valid_until(mut self, ts: impl Into<String>) -> Self {
        self.valid_until = Some(ts.into());
        self
    }

    pub fn layer(mut self, layer: impl Into<String>) -> Self {
        self.layer = layer.into();
        self
    }

    pub fn props(mut self, props: serde_json::Value) -> Self {
        self.props = Some(props);
        self
    }
}

/// One logged judge call — replayable (D8). Written by the facade after
/// every `judge()` round-trip, including capability probes.
#[derive(Debug, Clone)]
pub struct Decision {
    pub id: String,
    pub namespace: Option<String>,
    /// noul | choice | score | mixed
    pub qtype: String,
    pub state_sha256: String,
    pub model: String,
    pub request: String,
    pub response: String,
}

/// A stored edge row (read model; writes go through `Edge`).
#[derive(Debug, Clone)]
pub struct EdgeRow {
    pub id: String,
    pub src: String,
    pub dst: String,
    pub rel_id: String,
    pub weight: f64,
    pub judge_p: Option<f64>,
    pub status: String,
    pub evidence: Option<String>,
    pub valid_from: Option<String>,
    pub valid_until: Option<String>,
    pub layer: String,
    pub props: Option<serde_json::Value>,
}

/// Lookup result when checking whether an edge `(src, rel_label, dst)` already exists
/// in the namespace (used by ingestion corroboration).
#[derive(Debug, Clone)]
pub struct ExistingEdgeMatch {
    pub id: String,
    pub rel_id: String,
    pub status: String,
    pub judge_p: Option<f64>,
    pub has_human_review: bool,
}

/// Input payload for upserting per-source corroborating evidence on an edge.
#[derive(Debug, Clone)]
pub struct EdgeEvidenceInput {
    pub edge_id: String,
    pub source_id: String,
    pub section: Option<String>,
    pub quote: Option<String>,
    pub note: Option<String>,
}

/// One corroborating source entry for an edge (stored in `edge_evidence`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EdgeEvidenceRow {
    pub edge_id: String,
    pub source_id: String,
    pub source_uri: Option<String>,
    pub section: Option<String>,
    pub quote: Option<String>,
    pub note: Option<String>,
    pub judge_p: Option<f64>,
    pub decision_id: Option<String>,
    pub created_at: String,
    pub judged_at: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HitSource {
    Text,
    Semantic,
    Both,
}

/// One search hit. `rrf` is a raw rank statistic, **never** a probability
/// (D38); `p_relevant` is `None` until a real judge call fills it (Phase 4).
#[derive(Debug, Clone)]
pub struct Hit {
    pub id: String,
    pub label: String,
    pub kind: String,
    pub rank: u32,
    pub rrf: f32,
    pub via: HitSource,
    pub p_relevant: Option<f32>,
}

#[derive(Debug, Clone)]
pub enum RecallMode {
    TextOnly,
    /// Requires an embedder; returns `Error::NoEmbedder` without one.
    Hybrid,
    /// Vector arm alone — no FTS round-trip.
    SemanticOnly,
}

/// How `NodeUpdate` modifies `node.props` (Schema v8).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum PropsPatch {
    /// Replace the entire `props` JSON object (`None` clears `props` to SQL `NULL`).
    Replace(Option<serde_json::Value>),
    /// RFC 7396 JSON Merge Patch via SQLite `json_patch(COALESCE(props, '{}'), ?)`.
    /// Keys set to `null` in the patch remove those keys; omitted keys stay untouched.
    Merge(serde_json::Value),
}

/// How `NodeUpdate` modifies `node.slug` (Schema v9).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SlugPatch {
    /// Leave `node.slug` unchanged.
    #[default]
    Keep,
    /// Set `node.slug` to a new non-null value.
    Set(String),
    /// Explicitly clear `node.slug` to SQL `NULL`.
    Clear,
}

/// How `NodeUpdate` modifies `node.valid_from` or `node.valid_until` (Schema v10).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ValidTimePatch {
    /// Leave timestamp unchanged.
    #[default]
    Keep,
    /// Set timestamp (normalized to 24-char UTC on write).
    Set(String),
    /// Explicitly clear timestamp to SQL `NULL` (unbounded).
    Clear,
}

/// Field-level node update. `None` / `Keep` = leave unchanged.
/// Re-embedding is triggered ONLY when `label` or `body` actually changes;
/// updating `props`, `slug`, `kind`, or validity timestamps alone pays 0 embedder calls and 0 FTS writes.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct NodeUpdate {
    pub label: Option<String>,
    pub body: Option<String>,
    pub kind: Option<String>,
    #[serde(default)]
    pub slug: SlugPatch,
    pub props: Option<PropsPatch>,
    #[serde(default)]
    pub valid_from: ValidTimePatch,
    #[serde(default)]
    pub valid_until: ValidTimePatch,
}

impl NodeUpdate {
    /// Atomically merge-patch one or more keys into `node.props` (0 embedder calls).
    pub fn merge_props(patch: serde_json::Value) -> Self {
        Self {
            props: Some(PropsPatch::Merge(patch)),
            ..Default::default()
        }
    }

    /// Replace (or clear with `None`) the entire `node.props` object (0 embedder calls).
    pub fn replace_props(props: Option<serde_json::Value>) -> Self {
        Self {
            props: Some(PropsPatch::Replace(props)),
            ..Default::default()
        }
    }

    /// Set `node.slug` to a new value (0 embedder calls).
    pub fn set_slug(slug: impl Into<String>) -> Self {
        Self {
            slug: SlugPatch::Set(slug.into()),
            ..Default::default()
        }
    }

    /// Explicitly clear `node.slug` to SQL `NULL` (0 embedder calls).
    pub fn clear_slug() -> Self {
        Self {
            slug: SlugPatch::Clear,
            ..Default::default()
        }
    }

    /// Fluent helper to set `slug` on an existing `NodeUpdate`.
    pub fn with_slug(mut self, slug: impl Into<String>) -> Self {
        self.slug = SlugPatch::Set(slug.into());
        self
    }

    /// Fluent helper to clear `slug` to `NULL` on an existing `NodeUpdate`.
    pub fn with_clear_slug(mut self) -> Self {
        self.slug = SlugPatch::Clear;
        self
    }

    pub fn with_valid_from(mut self, ts: impl Into<String>) -> Self {
        self.valid_from = ValidTimePatch::Set(ts.into());
        self
    }

    pub fn with_clear_valid_from(mut self) -> Self {
        self.valid_from = ValidTimePatch::Clear;
        self
    }

    pub fn with_valid_until(mut self, ts: impl Into<String>) -> Self {
        self.valid_until = ValidTimePatch::Set(ts.into());
        self
    }

    pub fn with_clear_valid_until(mut self) -> Self {
        self.valid_until = ValidTimePatch::Clear;
        self
    }
}

/// Result of restoring a soft-deleted node (Schema v9).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RestoreOutcome {
    /// `true` if the node existed and was soft-deleted (now restored to active).
    pub restored: bool,
    /// `true` if the node existed and was already active (no-op).
    pub already_active: bool,
    /// Original slug that had to be cleared because another active node now holds it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleared_conflicting_slug: Option<String>,
    /// Final active slug on the restored node (if any).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slug: Option<String>,
    /// Human-readable note (e.g. explaining automatic slug conflict resolution).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Field-level edge update (Schema v10). `None` leaves the field unchanged.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EdgeUpdate {
    pub status: Option<EdgeStatus>,
    pub weight: Option<f64>,
    /// `Some(Some(p))` sets `judge_p = p`; `Some(None)` clears `judge_p = NULL`; `None` leaves unchanged.
    #[serde(default)]
    pub judge_p: Option<Option<f64>>,
    /// `Some(Some(ev))` sets `evidence`; `Some(None)` clears it; `None` leaves unchanged.
    #[serde(default)]
    pub evidence: Option<Option<String>>,
    /// `Some(Some(ts))` sets `valid_from` (normalized to 24-char UTC); `Some(None)` clears it; `None` leaves unchanged.
    #[serde(default)]
    pub valid_from: Option<Option<String>>,
    /// `Some(Some(ts))` sets `valid_until` (normalized to 24-char UTC); `Some(None)` clears it; `None` leaves unchanged.
    #[serde(default)]
    pub valid_until: Option<Option<String>>,
    pub layer: Option<String>,
    pub props: Option<PropsPatch>,
}

impl EdgeUpdate {
    /// Atomically RFC 7396 merge-patch one or more keys into `edge.props`.
    pub fn merge_props(patch: serde_json::Value) -> Self {
        Self {
            props: Some(PropsPatch::Merge(patch)),
            ..Default::default()
        }
    }

    /// Replace (or clear with `None`) the entire `edge.props` object.
    pub fn replace_props(props: Option<serde_json::Value>) -> Self {
        Self {
            props: Some(PropsPatch::Replace(props)),
            ..Default::default()
        }
    }
}

/// Structured, paginated filter for `GraphStore::query_edges` (Schema v10).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EdgeFilter {
    pub src: Option<String>,
    pub dst: Option<String>,
    pub rel_id: Option<String>,
    pub rel_label: Option<String>,
    /// Optional list of edge statuses (`None` defaults to `[Confirmed]`, or `[Confirmed, Superseded]` when `as_of` is set).
    pub statuses: Option<Vec<EdgeStatus>>,
    pub layers: Option<Vec<String>>,
    pub as_of: Option<String>,
    #[serde(default)]
    pub known_at: Option<String>,
    #[serde(default)]
    pub props: Vec<PropFilter>,
    #[serde(default = "default_edge_filter_limit")]
    pub limit: usize,
    #[serde(default)]
    pub offset: usize,
}

fn default_edge_filter_limit() -> usize {
    100
}

impl Default for EdgeFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl EdgeFilter {
    pub fn new() -> Self {
        Self {
            src: None,
            dst: None,
            rel_id: None,
            rel_label: None,
            statuses: None,
            layers: None,
            as_of: None,
            known_at: None,
            props: Vec::new(),
            limit: default_edge_filter_limit(),
            offset: 0,
        }
    }

    pub fn src(mut self, id: impl Into<String>) -> Self {
        self.src = Some(id.into());
        self
    }

    pub fn dst(mut self, id: impl Into<String>) -> Self {
        self.dst = Some(id.into());
        self
    }

    pub fn rel_id(mut self, id: impl Into<String>) -> Self {
        self.rel_id = Some(id.into());
        self
    }

    pub fn rel_label(mut self, label: impl Into<String>) -> Self {
        self.rel_label = Some(label.into());
        self
    }

    pub fn statuses(mut self, statuses: impl IntoIterator<Item = EdgeStatus>) -> Self {
        self.statuses = Some(statuses.into_iter().collect());
        self
    }

    pub fn layers(mut self, layers: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.layers = Some(layers.into_iter().map(Into::into).collect());
        self
    }

    pub fn as_of(mut self, ts: impl Into<String>) -> Self {
        self.as_of = Some(ts.into());
        self
    }

    pub fn known_at(mut self, ts: impl Into<String>) -> Self {
        self.known_at = Some(ts.into());
        self
    }

    pub fn known_at_opt(mut self, ts: Option<String>) -> Self {
        self.known_at = ts;
        self
    }

    pub fn prop(mut self, pred: PropFilter) -> Self {
        self.props.push(pred);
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

/// One operation inside an atomic `GraphStore::apply_batch` transaction (Schema v9/v10).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum BatchOp {
    CreateNode {
        node: Node,
        #[serde(default)]
        embedding: Option<Vec<f32>>,
    },
    UpdateNode {
        id: String,
        update: NodeUpdate,
        #[serde(default)]
        embedding: Option<Vec<f32>>,
    },
    SoftDeleteNode {
        id: String,
    },
    RestoreNode {
        id: String,
    },
    AddEdge {
        edge: Edge,
    },
    SetEdgeStatus {
        edge_id: String,
        status: EdgeStatus,
        #[serde(default)]
        reason: Option<String>,
    },
    UpdateEdge {
        edge_id: String,
        update: EdgeUpdate,
    },
    /// Reversible content-node alias (`alias_id -> canonical_id`, Schema v10).
    AliasNode {
        alias_id: String,
        canonical_id: String,
        #[serde(default)]
        source_id: Option<String>,
        #[serde(default)]
        judge_p: Option<f64>,
        #[serde(default)]
        decision_id: Option<String>,
    },
    /// Remove a content-node alias without losing any underlying nodes/edges/mentions (Schema v10).
    UnaliasNode {
        alias_id: String,
    },
}

/// Summary returned by an atomic `GraphStore::apply_batch` transaction (Schema v9).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BatchReport {
    pub created_node_ids: Vec<String>,
    pub updated_node_ids: Vec<String>,
    pub soft_deleted_node_ids: Vec<String>,
    pub restored_node_ids: Vec<String>,
    pub added_edge_ids: Vec<String>,
    pub updated_edge_ids: Vec<String>,
    pub notes: Vec<String>,
}

/// One predicate against `node.props` evaluated via parameterized SQLite `json_extract`.
/// Booleans are bound as SQLite integers `1`/`0` to match `json_extract`'s native return type.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum PropFilter {
    /// `json_extract(props, '$.path') = val` (or `IS NULL` when `val` is `Value::Null`).
    Eq(String, serde_json::Value),
    /// Property differs from `val` OR is missing/NULL.
    Ne(String, serde_json::Value),
    /// `json_extract(props, '$.path') IN (...)`.
    In(String, Vec<serde_json::Value>),
    /// Property is missing/NULL OR not in `vals` (unless `vals` explicitly includes `null`).
    NotIn(String, Vec<serde_json::Value>),
    /// `json_extract(props, '$.path') >= val` (numbers or ISO-8601 strings).
    Gte(String, serde_json::Value),
    /// `json_extract(props, '$.path') <= val`.
    Lte(String, serde_json::Value),
    /// `json_extract(props, '$.path') > val`.
    Gt(String, serde_json::Value),
    /// `json_extract(props, '$.path') < val`.
    Lt(String, serde_json::Value),
    /// `json_type(props, '$.path') IS NOT NULL`.
    Exists(String),
    /// `json_extract(props, '$.path') IS NULL OR json_extract(props, '$.path') = val`.
    /// Ideal for optional flags with default values (e.g. `MissingOrEq("archived", json!(false))`).
    MissingOrEq(String, serde_json::Value),
    /// `json_extract(props, '$.path') IS NULL OR json_extract(props, '$.path') <= val`.
    /// Ideal for half-open lower validity bounds (e.g. `valid_at <= peildatum`).
    MissingOrLte(String, serde_json::Value),
    /// `json_extract(props, '$.path') IS NULL OR json_extract(props, '$.path') > val`.
    /// Ideal for half-open upper validity bounds (e.g. `valid_until > peildatum`).
    MissingOrGt(String, serde_json::Value),
}

/// Evaluate `PropFilter` predicates against an in-memory JSON object (`node.props` / `edge.props`),
/// matching SQLite `json_extract` and PostgreSQL JSONB semantics (used by bi-temporal `known_at` queries).
pub fn matches_prop_filters(
    props: Option<&serde_json::Value>,
    preds: &[PropFilter],
) -> crate::error::Result<bool> {
    if preds.is_empty() {
        return Ok(true);
    }
    let extract = |path: &str| -> crate::error::Result<Option<&serde_json::Value>> {
        let jp = validate_prop_path(path)?;
        let Some(mut cur) = props else {
            return Ok(None);
        };
        let rest = jp.strip_prefix("$.").unwrap_or(&jp);
        for seg in rest.split('.') {
            let key = seg.trim_matches('"');
            match cur.get(key) {
                Some(next) => cur = next,
                None => return Ok(None),
            }
        }
        Ok(Some(cur))
    };
    let cmp_vals = |a: &serde_json::Value, b: &serde_json::Value| -> Option<std::cmp::Ordering> {
        match (a, b) {
            (serde_json::Value::Number(na), serde_json::Value::Number(nb)) => {
                na.as_f64()?.partial_cmp(&nb.as_f64()?)
            }
            (serde_json::Value::String(sa), serde_json::Value::String(sb)) => Some(sa.cmp(sb)),
            (serde_json::Value::Bool(ba), serde_json::Value::Bool(bb)) => Some(ba.cmp(bb)),
            _ => None,
        }
    };
    let eq_val = |a: &serde_json::Value, b: &serde_json::Value| -> bool {
        match (a, b) {
            (serde_json::Value::Number(na), serde_json::Value::Number(nb)) => {
                na.as_f64().zip(nb.as_f64()).is_some_and(|(x, y)| x == y)
            }
            _ => a == b,
        }
    };
    for pred in preds {
        let ok = match pred {
            PropFilter::Eq(p, v) => match extract(p)? {
                None | Some(serde_json::Value::Null) => v.is_null(),
                Some(actual) => eq_val(actual, v),
            },
            PropFilter::Ne(p, v) => match extract(p)? {
                None | Some(serde_json::Value::Null) => !v.is_null(),
                Some(actual) => !eq_val(actual, v),
            },
            PropFilter::In(p, vs) => match extract(p)? {
                None | Some(serde_json::Value::Null) => vs.iter().any(|v| v.is_null()),
                Some(actual) => vs.iter().any(|v| eq_val(actual, v)),
            },
            PropFilter::NotIn(p, vs) => {
                if vs.is_empty() {
                    true
                } else {
                    match extract(p)? {
                        None | Some(serde_json::Value::Null) => !vs.iter().any(|v| v.is_null()),
                        Some(actual) => !vs.iter().any(|v| eq_val(actual, v)),
                    }
                }
            }
            PropFilter::Gte(p, v) => extract(p)?
                .and_then(|a| cmp_vals(a, v))
                .is_some_and(|o| o != std::cmp::Ordering::Less),
            PropFilter::Lte(p, v) => extract(p)?
                .and_then(|a| cmp_vals(a, v))
                .is_some_and(|o| o != std::cmp::Ordering::Greater),
            PropFilter::Gt(p, v) => extract(p)?
                .and_then(|a| cmp_vals(a, v))
                .is_some_and(|o| o == std::cmp::Ordering::Greater),
            PropFilter::Lt(p, v) => extract(p)?
                .and_then(|a| cmp_vals(a, v))
                .is_some_and(|o| o == std::cmp::Ordering::Less),
            PropFilter::Exists(p) => matches!(extract(p)?, Some(v) if !v.is_null()),
            PropFilter::MissingOrEq(p, v) => match extract(p)? {
                None | Some(serde_json::Value::Null) => true,
                Some(actual) => eq_val(actual, v),
            },
            PropFilter::MissingOrLte(p, v) => match extract(p)? {
                None | Some(serde_json::Value::Null) => true,
                Some(actual) => cmp_vals(actual, v)
                    .is_some_and(|o| o != std::cmp::Ordering::Greater),
            },
            PropFilter::MissingOrGt(p, v) => match extract(p)? {
                None | Some(serde_json::Value::Null) => true,
                Some(actual) => cmp_vals(actual, v)
                    .is_some_and(|o| o == std::cmp::Ordering::Greater),
            },
        };
        if !ok {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Sort order for [`NodeFilter`] / `query_nodes`.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum NodeOrder {
    #[default]
    LabelAsc,
    CreatedDesc,
    UpdatedDesc,
    PropAsc(String),
    PropDesc(String),
}

/// Structured, paginated filter for `GraphStore::query_nodes` and `count_nodes` (Schema v8).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct NodeFilter {
    /// Optional single exact kind (convenience; merged with `kinds` when both are set).
    pub kind: Option<String>,
    /// Optional list of exact kinds (`IN (...)`, e.g. `["domain_concept", "open_norm"]`).
    pub kinds: Option<Vec<String>>,
    /// Optional list of overlay layers (`IN (...)`, e.g. `["base", "concepts"]`).
    pub layers: Option<Vec<String>>,
    /// Optional prefix filter on `node.slug` (`slug LIKE 'prefix%'`).
    pub slug_prefix: Option<String>,
    /// Include system metanodes (`relation`, `label`, `summary`); default `false` unless explicitly requested in `kind`/`kinds`.
    pub include_metanodes: bool,
    /// Include soft-deleted nodes (`deleted_at IS NOT NULL`); default `false` (Schema v9).
    #[serde(default)]
    pub include_deleted: bool,
    /// Return ONLY soft-deleted nodes (`deleted_at IS NOT NULL`); default `false` (Schema v9).
    /// Takes precedence over `include_deleted` when set.
    #[serde(default)]
    pub only_deleted: bool,
    /// Include nodes that are currently aliased to a canonical node in `node_alias`; default `false` (Schema v10).
    #[serde(default)]
    pub include_aliases: bool,
    /// Optional real-world validity timestamp (`[valid_from, valid_until)` at `as_of`, Schema v10).
    #[serde(default)]
    pub as_of: Option<String>,
    /// Optional transaction/system timestamp (`known_at`, reconstructing `node_version` history, Schema v10).
    #[serde(default)]
    pub known_at: Option<String>,
    /// AND-combined predicates evaluated against `node.props`.
    pub props: Vec<PropFilter>,
    pub order_by: NodeOrder,
    /// Maximum rows returned (default `200`, clamped to `1..=50_000`).
    pub limit: usize,
    /// Row offset for pagination (default `0`).
    pub offset: usize,
}

impl Default for NodeFilter {
    fn default() -> Self {
        Self {
            kind: None,
            kinds: None,
            layers: None,
            slug_prefix: None,
            include_metanodes: false,
            include_deleted: false,
            only_deleted: false,
            include_aliases: false,
            as_of: None,
            known_at: None,
            props: Vec::new(),
            order_by: NodeOrder::LabelAsc,
            limit: 200,
            offset: 0,
        }
    }
}

impl NodeFilter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn kind(mut self, kind: impl Into<String>) -> Self {
        self.kind = Some(kind.into());
        self
    }

    pub fn kinds<I, S>(mut self, kinds: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.kinds = Some(kinds.into_iter().map(Into::into).collect());
        self
    }

    pub fn layer(mut self, layer: impl Into<String>) -> Self {
        self.layers = Some(vec![layer.into()]);
        self
    }

    pub fn layers<I, S>(mut self, layers: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.layers = Some(layers.into_iter().map(Into::into).collect());
        self
    }

    pub fn slug_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.slug_prefix = Some(prefix.into());
        self
    }

    pub fn prop(mut self, pred: PropFilter) -> Self {
        self.props.push(pred);
        self
    }

    pub fn order_by(mut self, order: NodeOrder) -> Self {
        self.order_by = order;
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

    pub fn include_deleted(mut self, yes: bool) -> Self {
        self.include_deleted = yes;
        self
    }

    pub fn only_deleted(mut self, yes: bool) -> Self {
        self.only_deleted = yes;
        self
    }

    pub fn include_aliases(mut self, yes: bool) -> Self {
        self.include_aliases = yes;
        self
    }

    pub fn as_of(mut self, ts: impl Into<String>) -> Self {
        self.as_of = Some(ts.into());
        self
    }

    pub fn as_of_opt(mut self, ts: Option<String>) -> Self {
        self.as_of = ts;
        self
    }

    pub fn known_at(mut self, ts: impl Into<String>) -> Self {
        self.known_at = Some(ts.into());
        self
    }

    pub fn known_at_opt(mut self, ts: Option<String>) -> Self {
        self.known_at = ts;
        self
    }
}

#[derive(Debug, Clone)]
pub struct RecallOpts {
    pub limit: usize,
    pub kind: Option<String>,
    pub mode: RecallMode,
    /// Optional usage-based re-rank prior (Manage §5.2). None = OFF (default).
    pub usage_weight: Option<f32>,
    /// Optional overlay layer filter (`None` = all layers in namespace).
    pub layers: Option<Vec<String>>,
    /// Optional real-world validity timestamp (`as_of`, Schema v10).
    pub as_of: Option<String>,
    /// Optional transaction/system timestamp (`known_at`, reconstructing candidates via `node_version`, Schema v10).
    pub known_at: Option<String>,
}

impl RecallOpts {
    pub fn text_only(limit: usize) -> Self {
        Self { limit, kind: None, mode: RecallMode::TextOnly, usage_weight: None, layers: None, as_of: None, known_at: None }
    }

    pub fn hybrid(limit: usize) -> Self {
        Self { limit, kind: None, mode: RecallMode::Hybrid, usage_weight: None, layers: None, as_of: None, known_at: None }
    }

    pub fn semantic_only(limit: usize) -> Self {
        Self { limit, kind: None, mode: RecallMode::SemanticOnly, usage_weight: None, layers: None, as_of: None, known_at: None }
    }

    pub fn kind(mut self, kind: impl Into<String>) -> Self {
        self.kind = Some(kind.into());
        self
    }

    pub fn usage_weight(mut self, w: f32) -> Self {
        self.usage_weight = Some(w);
        self
    }

    pub fn layers(mut self, layers: &[impl AsRef<str>]) -> Self {
        self.layers = Some(layers.iter().map(|s| s.as_ref().to_string()).collect());
        self
    }

    pub fn layers_opt(mut self, layers: Option<Vec<String>>) -> Self {
        self.layers = layers;
        self
    }

    pub fn as_of(mut self, ts: impl Into<String>) -> Self {
        self.as_of = Some(ts.into());
        self
    }

    pub fn as_of_opt(mut self, ts: Option<String>) -> Self {
        self.as_of = ts;
        self
    }

    pub fn known_at(mut self, ts: impl Into<String>) -> Self {
        self.known_at = Some(ts.into());
        self
    }

    pub fn known_at_opt(mut self, ts: Option<String>) -> Self {
        self.known_at = ts;
        self
    }
}

/// Default judge probability threshold for relation tag assignment and on-the-fly induction.
pub const DEFAULT_TAG_THRESHOLD: f32 = 0.85;

/// Metadata for a `kind='label'` relation tag stored in core (`node` + `label_meta`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RelationTag {
    pub id: String,
    pub label: String,
    pub body: String,
    pub directional: bool,
    pub threshold: f32,
    pub source: String,
    pub last_checked_at: Option<String>,
    pub assigned_count: usize,
}

/// One relation node assigned to a `kind='label'` tag in `node_label`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TaggedRelationMember {
    pub rel_id: String,
    pub rel_label: String,
    /// `"forward"` | `"flipped"` | `"categorical"`
    pub orientation: String,
    pub p: f32,
}

/// Options controlling 4-step tag resolution / on-the-fly induction (`resolve_or_induce_tag`).
#[derive(Debug, Clone)]
pub struct TagResolveOpts {
    /// Optional 1-sentence Subject->Object definition used when inducing a new tag.
    pub description: Option<String>,
    /// Whether subject->object direction matters (default `true` when inducing).
    pub directional: Option<bool>,
    /// Judge probability threshold (`0.50..=0.99`). `None` uses `Epistia::default_tag_threshold()` (0.85).
    pub threshold: Option<f32>,
    /// When `true`, induce and persist a new tag if no existing tag matches and >= `min_matched_relations` match.
    pub auto_induce: bool,
    /// Minimum matched relations required before persisting a newly induced tag (default `1`;
    /// bottom-up clustering sets `2` to avoid persisting single-relation tags).
    pub min_matched_relations: usize,
    /// Provenance tag stored in `label_meta.source` / `node_label.source` (e.g. `"query_induced"`).
    pub source: String,
}

impl Default for TagResolveOpts {
    fn default() -> Self {
        Self {
            description: None,
            directional: None,
            threshold: None,
            auto_induce: true,
            min_matched_relations: 1,
            source: "query_induced".to_string(),
        }
    }
}

/// Outcome of `resolve_or_induce_tag`: the resolved (or newly induced) tag plus matched relations.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ResolvedTag {
    pub tag_id: String,
    pub tag_label: String,
    pub tag_body: String,
    pub directional: bool,
    pub induced: bool,
    /// True when the requested relation matched an existing directional tag in inverse direction.
    pub query_flipped: bool,
    pub newly_assigned: usize,
    pub matched_relations: Vec<TaggedRelationMember>,
    #[serde(default)]
    pub decision_ids: Vec<String>,
    #[serde(default)]
    pub call_stats: Vec<crate::reason::JudgeCallStats>,
}

/// Lightweight node projection (`id`, `label`, `kind`, `layer`) for overviews and clustering.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct NodeSummary {
    pub id: String,
    pub label: String,
    pub kind: String,
    pub layer: String,
}

/// Alias-resolved edge enriched with endpoint and relation node metadata.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ResolvedEdgeRow {
    pub id: String,
    pub src: String,
    pub dst: String,
    pub src_label: String,
    pub src_kind: String,
    pub src_body: String,
    pub dst_label: String,
    pub dst_kind: String,
    pub dst_body: String,
    pub rel_id: String,
    pub rel_label: String,
    pub rel_body: String,
    pub weight: f64,
    pub judge_p: Option<f64>,
    pub status: String,
    pub created_at: String,
    pub evidence: Option<String>,
    pub valid_from: Option<String>,
    pub valid_until: Option<String>,
    pub layer: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub props: Option<serde_json::Value>,
}

/// Metadata describing an overlay layer within a namespace (`layer_meta` table).
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct LayerMeta {
    pub name: String,
    pub label: Option<String>,
    pub color: Option<String>,
    pub description: Option<String>,
    #[serde(default)]
    pub readonly: bool,
    pub source_ref: Option<String>,
    #[serde(default)]
    pub sort_order: i64,
}

impl LayerMeta {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Default::default()
        }
    }
}

/// Layer metadata enriched with live node and edge counts (for Studio & CLI).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LayerInfo {
    pub name: String,
    pub label: String,
    pub color: Option<String>,
    pub description: Option<String>,
    pub readonly: bool,
    pub source_ref: Option<String>,
    pub sort_order: i64,
    pub node_count: usize,
    pub edge_count: usize,
}

/// Portable snapshot of nodes, embeddings, edges, sources, and mentions exported
/// from a `GraphStore` for cross-DB `import_layer` synchronization.
#[derive(Debug, Clone, Default)]
pub struct LayerSnapshot {
    pub sources: Vec<(String, String, Option<String>, String)>, // (id, uri, mime, payload)
    pub nodes: Vec<(Node, Option<Vec<f32>>)>,
    pub edges: Vec<EdgeRow>,
    pub mentions: Vec<(String, String, i64, i64)>, // (node_id, source_id, char_start, char_end)
}

/// Result of importing/synchronizing an external graph snapshot into a target layer.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct LayerImportReport {
    pub target_layer: String,
    pub nodes_upserted: usize,
    pub nodes_removed: usize,
    pub edges_upserted: usize,
    pub sources_imported: usize,
    pub mentions_imported: usize,
    pub vectors_copied: usize,
    pub readonly: bool,
}

/// Lightweight active content edge row used by community detection.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CommunityEdge {
    pub id: String,
    pub src: String,
    pub dst: String,
    pub rel_label: String,
    pub weight: f32,
    pub judge_p: Option<f32>,
    pub status: String,
    /// Number of distinct corroborating sources in `edge_evidence` (at least 1 when confirmed).
    #[serde(default = "default_one_usize")]
    pub source_count: usize,
}

fn default_one_usize() -> usize {
    1
}

/// One node mention anchored to a source document.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct NodeMention {
    pub node_id: String,
    pub source_id: String,
    pub uri: String,
    pub char_start: Option<i64>,
    pub char_end: Option<i64>,
    pub ingested_at: String,
}

/// Logged decision summary row (without full response payload).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DecisionSummary {
    pub id: String,
    pub qtype: String,
    pub model: String,
    pub created_at: String,
    pub state_sha256: String,
    pub request: String,
}

/// Full archived decision row for inspection and replay.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DecisionRecord {
    pub id: String,
    pub namespace: Option<String>,
    pub qtype: String,
    pub state_sha256: String,
    pub model: String,
    pub created_at: String,
    pub request: String,
    pub response: String,
}

/// Relation alias entry (`alias_id -> canonical_id`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RelationAliasRow {
    pub alias_id: String,
    pub canonical_id: String,
    pub judge_p: Option<f64>,
    pub canonical_label: String,
}

/// Reversible content-node alias entry (`alias_id -> canonical_id`, Schema v10).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct NodeAliasRow {
    pub alias_id: String,
    pub canonical_id: String,
    pub alias_label: String,
    pub canonical_label: String,
    #[serde(default)]
    pub source_id: Option<String>,
    #[serde(default)]
    pub judge_p: Option<f64>,
    #[serde(default)]
    pub decision_id: Option<String>,
    pub created_at: String,
}

/// Relation inverse pair (`rel_a <-> rel_b`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RelationInverseRow {
    pub rel_a: String,
    pub rel_b: String,
    pub judge_p: Option<f64>,
    pub label_a: String,
    pub label_b: String,
}

/// One side of a recorded contradiction with its resolved triple & metadata.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ContradictionEdgeSummary {
    pub id: String,
    pub src_label: String,
    pub rel_label: String,
    pub rel_body: String,
    pub dst_label: String,
    pub status: String,
    pub judge_p: Option<f64>,
    pub created_at: String,
    pub evidence: Option<String>,
}

/// Recorded contradiction between two edges with full resolved metadata.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ContradictionDetail {
    pub id: String,
    pub judge_p: Option<f64>,
    pub decision_id: Option<String>,
    pub resolved: bool,
    pub created_at: String,
    pub edge_a: ContradictionEdgeSummary,
    pub edge_b: ContradictionEdgeSummary,
}

/// Aggregate namespace counts for Studio stats & maintenance health.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct NamespaceStats {
    pub nodes_by_kind: std::collections::BTreeMap<String, i64>,
    pub edges_by_status: std::collections::BTreeMap<String, i64>,
    pub content_nodes: i64,
    pub relation_nodes: i64,
    pub label_tags: i64,
    pub untagged_relations: i64,
    pub confirmed_edges: i64,
    #[serde(default)]
    pub tentative_edges: i64,
    pub proposed_edges: i64,
    pub unjudged_edges: i64,
    pub rejected_edges: i64,
    pub superseded_edges: i64,
    pub aliases: i64,
    pub inverses: i64,
    pub total_contradictions: i64,
    pub open_contradictions: i64,
    pub variant_links: i64,
    pub decisions: i64,
    pub sources: i64,
}

/// One top-used node row across the store (used by `epistia-manage` reporting).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GlobalUsageRow {
    pub id: String,
    pub label: String,
    pub use_count: i64,
    pub recall_hits: i64,
    pub traversal_visits: i64,
    pub judge_inclusions: i64,
}

/// Cross-namespace node & usage aggregate (used by `epistia-manage` report/measure).
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct GlobalUsageSummary {
    pub total_nodes: i64,
    pub usage_total: i64,
    pub usage_max: i64,
    pub top_nodes: Vec<GlobalUsageRow>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structural_role_unifies_subject_and_claim_kinds_without_leaking_metanodes() {
        for k in ["topic", "entity", "concept", "event", "server", "framework"] {
            assert_eq!(structural_role(k), "topic");
        }
        assert_eq!(structural_role("claim"), "claim");
        assert_eq!(structural_role("fact"), "claim");
        assert_eq!(structural_role("document"), "document");
        assert_eq!(structural_role("relation"), "relation");
        assert_eq!(structural_role("label"), "label");
        assert_eq!(structural_role("summary"), "summary");

        // Cross-extractor stability: querying "entity" or "topic" matches both "concept" and "topic"
        assert!(kind_matches_filter("concept", "entity"));
        assert!(kind_matches_filter("topic", "entity"));
        assert!(kind_matches_filter("entity", "topic"));
        assert!(!kind_matches_filter("claim", "topic"));
        assert!(!kind_matches_filter("fact", "entity"));
        assert!(!kind_matches_filter("summary", "topic"));
        assert!(!kind_matches_filter("summary", "entity"));
        assert!(kind_matches_filter("summary", "summary"));
        assert!(kind_matches_filter("fact", "claim"));
        assert!(!kind_matches_filter("topic", "document"));
    }
}
