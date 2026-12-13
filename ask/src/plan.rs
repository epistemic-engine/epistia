//! Typed, auditable `QueryPlan` and LLM-backed question router.
//!
//! The router's ONLY job is translating a free-text question into a structured
//! `QueryPlan`. It never judges truth itself — execution and epistemic verdicts
//! happen deterministically in `execute.rs` using pure `epistia` core primitives.

use epistia::Epistia;
use serde::{Deserialize, Serialize};

use crate::llm::Llm;

fn default_true() -> bool {
    true
}

fn default_one() -> usize {
    1
}

fn default_evidence_mode() -> String {
    "fast".to_string()
}

/// Structured node property filter condition for `SymbolicKind::QueryNodes`,
/// `QueryPlan::UniversalCheck`, `QueryPlan::ListMatching`, `QueryPlan::EvidencePack`,
/// and `SymbolicKind::CheckInvariants`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PropCondition {
    /// JSON property path relative to `node.props` (e.g. `"review_status"` or `"$.version"`).
    pub path: String,
    /// Comparison operator: `"eq"`, `"ne"`, `"missing_or_eq"`, `"in"`, `"not_in"`, `"gte"`, `"lte"`, `"gt"`, `"lt"`, `"missing_or_lte"`, `"missing_or_gt"`, or `"exists"`.
    pub op: String,
    /// Comparison value (required for all operators except `"exists"`).
    #[serde(default)]
    pub value: Option<serde_json::Value>,
}

/// Relation requirement for a single declarative rule in `SymbolicKind::CheckInvariants`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RelationRequirement {
    /// Allowed relation labels (case-insensitive exact match; empty = any relation).
    #[serde(default)]
    pub rel_labels: Vec<String>,
    /// Traversal direction from the checked subject: `"out"` (default), `"in"`, or `"both"`.
    #[serde(default)]
    pub direction: Option<String>,
    /// Optional required layer(s) of the connected neighbor node.
    #[serde(default)]
    pub target_layers: Option<Vec<String>>,
    /// Optional required kind(s) of the connected neighbor node.
    #[serde(default)]
    pub target_kinds: Option<Vec<String>>,
    /// Minimum matching edges required per subject node (default `1`).
    #[serde(default = "default_one")]
    pub min_count: usize,
    /// Optional maximum matching edges allowed per subject node.
    #[serde(default)]
    pub max_count: Option<usize>,
    /// Include `proposed` tentative edges in addition to `confirmed` (default `false`).
    #[serde(default)]
    pub include_tentative: bool,
}

/// Single declarative graph invariant checked in a 0-LLM deterministic SQL/graph pass.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InvariantRule {
    /// Short identifier returned in the report (e.g. `"every_concept_has_source"`).
    pub id: String,
    #[serde(default)]
    pub description: Option<String>,
    /// Subject selector: optional node kinds.
    #[serde(default)]
    pub kinds: Option<Vec<String>>,
    /// Subject selector: optional overlay layers (falls back to plan `layers`).
    #[serde(default)]
    pub layers: Option<Vec<String>>,
    /// Subject selector: optional slug prefix.
    #[serde(default)]
    pub slug_prefix: Option<String>,
    /// Subject selector: optional `node.props` filter conditions.
    #[serde(default)]
    pub props: Vec<PropCondition>,
    /// Optional relation cardinality requirement on every selected subject.
    #[serde(default)]
    pub require_relation: Option<RelationRequirement>,
    /// Optional `node.props` conditions that every selected subject must satisfy.
    #[serde(default)]
    pub require_props: Vec<PropCondition>,
}

/// One item in [`QueryPlan::BatchAtomicClaims`]: accepts either a plain claim string
/// or a tagged object `{"id": "...", "claim": "..."}`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum BatchClaimItem {
    Tagged { id: String, claim: String },
    Text(String),
}

impl BatchClaimItem {
    pub fn claim_text(&self) -> &str {
        match self {
            BatchClaimItem::Tagged { claim, .. } => claim.as_str(),
            BatchClaimItem::Text(s) => s.as_str(),
        }
    }

    pub fn id_or_index(&self, idx: usize) -> String {
        match self {
            BatchClaimItem::Tagged { id, .. } if !id.trim().is_empty() => id.clone(),
            _ => format!("claim_{}", idx + 1),
        }
    }
}

/// Deterministic full-graph SQL checks (0 LLM, <1 ms when exact/cached; optionally
/// uses 4-step relation tag resolution & on-the-fly induction when a judge is present).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum SymbolicKind {
    /// Find targets shared by >= 2 distinct confirmed sources under the same relation (or relation tag).
    /// Set `expect_unique = true` when verifying "no two X share Y" (finding any group refutes it).
    SharedTargets {
        #[serde(default)]
        rel_label: Option<String>,
        #[serde(default)]
        rel_description: Option<String>,
        #[serde(default)]
        directional: Option<bool>,
        #[serde(default)]
        tag_threshold: Option<f32>,
        #[serde(default = "default_true")]
        auto_induce: bool,
        #[serde(default)]
        expect_unique: bool,
    },
    /// Count confirmed edges (and distinct sources/targets) grouped by relation label (or relation tag).
    RelationCounts {
        #[serde(default)]
        rel_label: Option<String>,
        #[serde(default)]
        rel_description: Option<String>,
        #[serde(default)]
        directional: Option<bool>,
        #[serde(default)]
        tag_threshold: Option<f32>,
        #[serde(default = "default_true")]
        auto_induce: bool,
    },
    /// Find content nodes lacking a confirmed outgoing (or incoming) relation (or relation tag).
    /// Set `expect_none_missing = true` when verifying "every X has relation Y".
    MissingRelation {
        #[serde(default)]
        kind: Option<String>,
        rel_label: String,
        #[serde(default)]
        rel_description: Option<String>,
        #[serde(default)]
        directional: Option<bool>,
        #[serde(default)]
        tag_threshold: Option<f32>,
        #[serde(default = "default_true")]
        auto_induce: bool,
        #[serde(default = "default_true")]
        outgoing: bool,
        #[serde(default)]
        expect_none_missing: bool,
    },
    /// Deterministic SQL query over structured node metadata (`kind`, `layers`, `props`, `updated_at`).
    QueryNodes {
        #[serde(default)]
        kinds: Option<Vec<String>>,
        #[serde(default)]
        layers: Option<Vec<String>>,
        #[serde(default)]
        slug_prefix: Option<String>,
        #[serde(default, alias = "prop_filters")]
        props: Vec<PropCondition>,
        #[serde(default)]
        include_body: bool,
        #[serde(default)]
        order_by: Option<String>,
        #[serde(default)]
        limit: Option<usize>,
        #[serde(default)]
        offset: Option<usize>,
    },
    /// Deterministic SQL query over structured edge metadata (`src`, `dst`, `rel_label`, `statuses`, `layers`, `props`, `as_of`) (Schema v10).
    QueryEdges {
        #[serde(default)]
        src: Option<String>,
        #[serde(default)]
        dst: Option<String>,
        #[serde(default)]
        rel_id: Option<String>,
        #[serde(default)]
        rel_label: Option<String>,
        #[serde(default)]
        statuses: Option<Vec<String>>,
        #[serde(default)]
        layers: Option<Vec<String>>,
        #[serde(default, alias = "prop_filters")]
        props: Vec<PropCondition>,
        #[serde(default)]
        limit: Option<usize>,
        #[serde(default)]
        offset: Option<usize>,
    },
    /// Deterministic N-hop graph traversal (0 LLM, 0 Judge):
    /// - `"neighborhood"`: k-hop ego subgraph around `start_ids`/`start_slugs`
    /// - `"reachable"`: directed/undirected closure (e.g. downstream impact chain)
    /// - `"path_between"`: shortest path(s) from `start_ids`/`start_slugs` to `target_ids`/`target_slugs`
    Traverse {
        mode: String,
        #[serde(default)]
        start_ids: Vec<String>,
        #[serde(default)]
        start_slugs: Vec<String>,
        #[serde(default)]
        target_ids: Vec<String>,
        #[serde(default)]
        target_slugs: Vec<String>,
        /// `"out"`, `"in"`, or `"both"` (default `"both"` for neighborhood, `"out"` otherwise).
        #[serde(default)]
        direction: Option<String>,
        /// Optional relation label whitelist (case-insensitive; empty = all relations).
        #[serde(default)]
        rel_labels: Vec<String>,
        /// Optional overlay layer filter for edges & visited nodes (falls back to plan `layers`).
        #[serde(default)]
        layers: Option<Vec<String>>,
        /// Optional layers where matching nodes are recorded without expanding further.
        #[serde(default)]
        stop_layers: Vec<String>,
        /// Max hop depth (default 2 for neighborhood, 4 for reachable/path_between; clamped 1..=8).
        #[serde(default)]
        max_hops: Option<u8>,
        /// Safety cap on visited nodes (default 200, max 1000).
        #[serde(default)]
        max_nodes: Option<usize>,
        /// Safety cap on returned edges (default 500, max 2000).
        #[serde(default)]
        max_edges: Option<usize>,
        /// Include `proposed` tentative edges in addition to `confirmed` (default `false`).
        #[serde(default)]
        include_tentative: bool,
    },
    /// Evaluate a batch of declarative graph invariants in one deterministic 0-LLM pass.
    CheckInvariants {
        rules: Vec<InvariantRule>,
        /// Max violating nodes reported per rule (default 50, max 500).
        #[serde(default)]
        max_violations_per_rule: Option<usize>,
    },
}

/// Structured execution plan emitted by the router (or supplied directly by an AI harness).
/// Every variant accepts an optional ISO-8601 `as_of` timestamp for bi-temporal point-in-time queries
/// and an optional `layers` filter (`None` = all layers in namespace).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum QueryPlan {
    /// Single atomic positive claim evaluated against confirmed graph + I11 spans via Kev.
    AtomicClaim {
        claim: String,
        #[serde(default)]
        as_of: Option<String>,
        #[serde(default)]
        layers: Option<Vec<String>>,
    },
    /// Negated claim ("X does not do Y") decomposed into an atomic positive claim.
    /// Executor applies deterministic Open-World semantics (absence of evidence -> open_world_unproven).
    NegatedClaim {
        positive_claim: String,
        #[serde(default)]
        as_of: Option<String>,
        #[serde(default)]
        layers: Option<Vec<String>>,
    },
    /// Universal check ("all/every X satisfy P(X)") executed as a C1-batched Kev pass.
    UniversalCheck {
        #[serde(default)]
        node_kind: Option<String>,
        #[serde(default)]
        subject_query: Option<String>,
        /// Atomic positive predicate containing `{subject}`, e.g. `"{subject} exposes VS Code"`.
        predicate_template: String,
        /// Optional structured `node.props` filter on candidate subjects.
        #[serde(default, alias = "prop_filters")]
        props: Vec<PropCondition>,
        #[serde(default)]
        as_of: Option<String>,
        #[serde(default)]
        layers: Option<Vec<String>>,
    },
    /// Existential negation ("no/never X satisfies P(X)") executed by searching for a positive counterexample.
    CounterexampleSearch {
        search_query: String,
        /// Atomic positive predicate containing `{subject}`, e.g. `"{subject} runs on port 8080"`.
        predicate_template: String,
        #[serde(default)]
        as_of: Option<String>,
        #[serde(default)]
        layers: Option<Vec<String>>,
    },
    /// Deterministic full-graph SQL check (uniqueness, counts, missing relations).
    SymbolicCheck {
        check: SymbolicKind,
        #[serde(default)]
        as_of: Option<String>,
        #[serde(default)]
        layers: Option<Vec<String>>,
    },
    /// Open single-winner choice question ("which server runs PostgreSQL?") delegated to core P2 `reason_with_kind`.
    ChoiceQuestion {
        query: String,
        #[serde(default)]
        node_kind: Option<String>,
        #[serde(default)]
        funnel: Option<usize>,
        #[serde(default)]
        hops: Option<u8>,
        #[serde(default)]
        as_of: Option<String>,
        #[serde(default)]
        layers: Option<Vec<String>>,
    },
    /// Plural / multi-answer lookup ("which systems use GPT-4o-mini?", "which methods were evaluated on LOCOMO?").
    /// Uses judge-guided multi-hop beam expansion + PPR + C1-batched `noul` entailment to return
    /// every matching subject with an independent calibrated probability (plus explicit `uncertain` items).
    ListMatching {
        search_query: String,
        /// Atomic positive predicate containing `{subject}`, e.g. `"{subject} uses GPT-4o-mini"`.
        predicate_template: String,
        #[serde(default)]
        node_kind: Option<String>,
        /// Optional structured `node.props` filter on candidate subjects.
        #[serde(default, alias = "prop_filters")]
        props: Vec<PropCondition>,
        #[serde(default)]
        max_candidates: Option<usize>,
        #[serde(default)]
        max_hops: Option<u8>,
        #[serde(default)]
        as_of: Option<String>,
        #[serde(default)]
        layers: Option<Vec<String>>,
    },
    /// Corpus-wide thematic / global sensemaking over the community summaries overlay layer
    /// (e.g. "what are the main themes in this corpus?", "summarize the major topics covered").
    GlobalSummary {
        query: String,
        /// Overlay layer holding `kind = 'summary'` nodes (default `"summaries"`).
        #[serde(default)]
        summary_layer: Option<String>,
        /// Maximum community summaries to include in the returned synthesis payload (default `12`).
        #[serde(default)]
        limit: Option<usize>,
        #[serde(default)]
        as_of: Option<String>,
        #[serde(default)]
        layers: Option<Vec<String>>,
    },
    /// Zero-router structured evidence retrieval combining hybrid recall, bounded 1–2 hop
    /// graph expansion, verbatim source spans, and optional calibrated Judge relevance
    /// filtering (`mode: "fast"` = 0 LLM / 0 Judge; `mode: "verified"` = Judge-filtered
    /// with honest `none_relevant` abstention).
    EvidencePack {
        query: String,
        /// `"fast"` (default, 0 LLM / 0 Judge) or `"verified"` (C1-batched Judge relevance gate).
        #[serde(default = "default_evidence_mode")]
        mode: String,
        #[serde(default)]
        node_kind: Option<String>,
        #[serde(default, alias = "prop_filters")]
        props: Vec<PropCondition>,
        #[serde(default)]
        top_k: Option<usize>,
        #[serde(default)]
        hops: Option<u8>,
        #[serde(default)]
        max_edges: Option<usize>,
        #[serde(default = "default_true")]
        include_source_spans: bool,
        #[serde(default)]
        max_spans_per_item: Option<usize>,
        #[serde(default)]
        as_of: Option<String>,
        #[serde(default)]
        layers: Option<Vec<String>>,
    },
    /// Audit candidate overlay layer(s) (`source_layers`) against authoritative layer(s)
    /// (`reference_layers`) for substantive contradictions using the calibrated Judge,
    /// respecting `as_of` and filtering out non-exclusive relations by default.
    CrossLayerContradictions {
        source_layers: Vec<String>,
        reference_layers: Vec<String>,
        /// Optional relation label whitelist (empty = all except broad non-exclusive relations).
        #[serde(default)]
        rel_labels: Vec<String>,
        /// Optional focus keywords to narrow candidate pairing.
        #[serde(default)]
        focus_query: Option<String>,
        /// Minimum token/embedding similarity (0.0..=1.0, default 0.55) for cross-layer claim pairing.
        #[serde(default)]
        min_similarity: Option<f32>,
        /// Max candidate pairs judged in one call (default 40, max 200).
        #[serde(default)]
        max_pairs: Option<usize>,
        /// Include `proposed` edges from `source_layers` so drafts can be audited before confirmation (default `true`).
        #[serde(default = "default_true")]
        include_proposed_source: bool,
        /// Persist accepted edge contradictions into the `contradiction` table (default `false` = read-only audit).
        #[serde(default)]
        record: bool,
        #[serde(default)]
        as_of: Option<String>,
        #[serde(default)]
        layers: Option<Vec<String>>,
    },
    /// Verify multiple atomic positive claims in one bounded-parallel Judge run,
    /// keeping per-claim C1 subgraph context clean while avoiding N sequential round-trips.
    BatchAtomicClaims {
        claims: Vec<BatchClaimItem>,
        /// Bounded parallel claim evaluations (default 4, clamped 1..=16).
        #[serde(default)]
        concurrency: Option<usize>,
        #[serde(default)]
        as_of: Option<String>,
        #[serde(default)]
        layers: Option<Vec<String>>,
    },
}

impl QueryPlan {
    pub fn as_of(&self) -> Option<&str> {
        match self {
            QueryPlan::AtomicClaim { as_of, .. }
            | QueryPlan::NegatedClaim { as_of, .. }
            | QueryPlan::UniversalCheck { as_of, .. }
            | QueryPlan::CounterexampleSearch { as_of, .. }
            | QueryPlan::SymbolicCheck { as_of, .. }
            | QueryPlan::ChoiceQuestion { as_of, .. }
            | QueryPlan::ListMatching { as_of, .. }
            | QueryPlan::GlobalSummary { as_of, .. }
            | QueryPlan::EvidencePack { as_of, .. }
            | QueryPlan::CrossLayerContradictions { as_of, .. }
            | QueryPlan::BatchAtomicClaims { as_of, .. } => {
                as_of.as_deref().map(str::trim).filter(|s| !s.is_empty())
            }
        }
    }

    pub fn layers(&self) -> Option<Vec<String>> {
        let raw = match self {
            QueryPlan::AtomicClaim { layers, .. }
            | QueryPlan::NegatedClaim { layers, .. }
            | QueryPlan::UniversalCheck { layers, .. }
            | QueryPlan::CounterexampleSearch { layers, .. }
            | QueryPlan::SymbolicCheck { layers, .. }
            | QueryPlan::ChoiceQuestion { layers, .. }
            | QueryPlan::ListMatching { layers, .. }
            | QueryPlan::GlobalSummary { layers, .. }
            | QueryPlan::EvidencePack { layers, .. }
            | QueryPlan::CrossLayerContradictions { layers, .. }
            | QueryPlan::BatchAtomicClaims { layers, .. } => layers.as_ref(),
        }?;
        let cleaned: Vec<String> = raw
            .iter()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        if cleaned.is_empty() {
            None
        } else {
            Some(cleaned)
        }
    }

    pub fn set_as_of_if_unset(&mut self, ts: Option<String>) {
        let Some(t) = ts.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) else {
            return;
        };
        let slot = match self {
            QueryPlan::AtomicClaim { as_of, .. }
            | QueryPlan::NegatedClaim { as_of, .. }
            | QueryPlan::UniversalCheck { as_of, .. }
            | QueryPlan::CounterexampleSearch { as_of, .. }
            | QueryPlan::SymbolicCheck { as_of, .. }
            | QueryPlan::ChoiceQuestion { as_of, .. }
            | QueryPlan::ListMatching { as_of, .. }
            | QueryPlan::GlobalSummary { as_of, .. }
            | QueryPlan::EvidencePack { as_of, .. }
            | QueryPlan::CrossLayerContradictions { as_of, .. }
            | QueryPlan::BatchAtomicClaims { as_of, .. } => as_of,
        };
        if slot.is_none() {
            *slot = Some(t);
        }
    }

    pub fn set_layers_if_unset(&mut self, ls: Option<Vec<String>>) {
        let Some(raw) = ls else { return };
        let cleaned: Vec<String> = raw
            .into_iter()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        if cleaned.is_empty() {
            return;
        }
        let slot = match self {
            QueryPlan::AtomicClaim { layers, .. }
            | QueryPlan::NegatedClaim { layers, .. }
            | QueryPlan::UniversalCheck { layers, .. }
            | QueryPlan::CounterexampleSearch { layers, .. }
            | QueryPlan::SymbolicCheck { layers, .. }
            | QueryPlan::ChoiceQuestion { layers, .. }
            | QueryPlan::ListMatching { layers, .. }
            | QueryPlan::GlobalSummary { layers, .. }
            | QueryPlan::EvidencePack { layers, .. }
            | QueryPlan::CrossLayerContradictions { layers, .. }
            | QueryPlan::BatchAtomicClaims { layers, .. } => layers,
        };
        if slot.is_none() {
            *slot = Some(cleaned);
        }
    }
}

const ROUTER_SYSTEM_PROMPT: &str = r#"You are a query router for the Epistia knowledge graph.
Translate the user's question into ONE valid JSON object (no prose, no markdown fences) matching one of these exact schemas:

1. Atomic positive claim (single positive fact to verify; NO negations or quantifiers like not/no/all/every/never/none):
   {"kind":"atomic_claim","claim":"<atomic positive statement>"}

2. Negated claim ("X does not Y", "X isn't Y"):
   {"kind":"negated_claim","positive_claim":"<atomic positive version of the claim without negation>"}

3. Universal check ("all/every X do Y"):
   {"kind":"universal_check","node_kind":"<optional node kind from schema or null>","subject_query":"<optional keywords to select X or null>","predicate_template":"{subject} <atomic positive predicate>"}

4. Existential negation ("no X does Y", "nothing runs on port 8080", "never"):
   {"kind":"counterexample_search","search_query":"<keywords for candidate counterexamples>","predicate_template":"{subject} <atomic positive predicate>"}

5. Deterministic symbolic SQL check (uniqueness / shared targets / edge counts / missing relations; automatically tag-aware across synonymous/inverse relations):
   - Shared target / uniqueness ("do two X share a Y?", "no two services share a host"):
     {"kind":"symbolic_check","check":{"op":"shared_targets","rel_label":"<existing relation tag, relation label, or short concept name, or null>","rel_description":"<optional 1-sentence Subject->Object definition if proposing a new concept>","directional":true,"expect_unique":true|false}}
   - Relation counts ("how many edges/hosts use relation R?"):
     {"kind":"symbolic_check","check":{"op":"relation_counts","rel_label":"<optional relation tag/label or null>","rel_description":"<optional 1-sentence Subject->Object definition>","directional":true}}
   - Missing relation ("which nodes lack relation R?", "does every node have relation R?"):
     {"kind":"symbolic_check","check":{"op":"missing_relation","kind":"<optional node kind or null>","rel_label":"<existing relation tag, relation label, or short concept name>","rel_description":"<optional 1-sentence Subject->Object definition if proposing a new concept>","directional":true,"outgoing":true,"expect_none_missing":true|false}}
   - Structured node property query ("list all nodes of kind K where prop P equals V", "count nodes with prop P"):
     {"kind":"symbolic_check","check":{"op":"query_nodes","kinds":["<optional kind>"],"layers":["<optional layer>"],"slug_prefix":"<optional slug prefix>","props":[{"path":"<prop path>","op":"eq|ne|missing_or_eq|in|gte|lte|gt|lt|missing_or_lte|missing_or_gt|exists","value":<optional JSON value>}],"include_body":false,"order_by":"updated_desc|created_desc|label_asc|prop_asc:<path>|prop_desc:<path>","limit":50,"offset":0}}

6. Single-winner choice / unique lookup ("which server runs PostgreSQL?", "where did PostgreSQL run in March 2025?", "which framework introduced X?", "which approach fits best?"):
   {"kind":"choice_question","query":"<clean question>","node_kind":"<usually null, or 'topic' to focus on subjects/systems/tools/datasets/concepts while skipping verbose sentence-level claims>"}

7. Plural / multi-answer / set-returning lookup ("which systems use GPT-4o-mini?", "which methods were evaluated on LOCOMO?", "list all services hosted on Mimir", "welke systemen gebruiken X?"):
   {"kind":"list_matching","search_query":"<anchor keywords from the question, e.g. 'GPT-4o-mini' or 'LOCOMO'>","predicate_template":"{subject} <atomic positive predicate with concrete object, NEVER {object}>","node_kind":"<usually 'topic' or null>","max_candidates":25,"max_hops":2}

8. Global thematic sensemaking / corpus overview ("what are the main themes in this graph?", "summarize the corpus", "give an overview of all topics covered", "wat zijn de hoofdthema's?"):
   {"kind":"global_summary","query":"<clean overview question>","summary_layer":"summaries","limit":12}

Rules:
- NEVER include words like "no", "not", "all", "every", "none", "never", "any", "nothing", "nobody" inside `claim`, `positive_claim`, or `predicate_template` (D35).
- In `predicate_template`, ONLY `{subject}` is allowed as a placeholder — NEVER emit `{object}` or any other `{...}` placeholder (always write the concrete target from the question, e.g. `"{subject} runs PostgreSQL"` or `"{subject} was evaluated on LOCOMO"`).
- Use `Available relation tags` FIRST (then `Available confirmed relation labels`) for `symbolic_check.rel_label`. When proposing a new concept not yet in `Available relation tags`, include a concise `rel_description` ("Subject ... Object") and `directional` (`true` for asymmetric relations like `evaluated_on`/`part_of`, `false` for symmetric relations like `compares`/`similar_to`). Do NOT force free-text `claim`, `positive_claim`, or `predicate_template` into schema relation names.
- Preserve the exact subject->object direction of the user's question (e.g. "Does Server X run Service Y?" / "Draait Server X Service Y?" -> "Server X runs Service Y", NEVER inverted into "Server X is hosted on Service Y").
- Prefer `symbolic_check` when the question asks about shared targets, uniqueness, counts, or missing relations that match the provided namespace relation labels.
- Prefer `choice_question` for SINGULAR / unique / best-fit lookup questions ("which framework introduced X?", "which server runs Y?", "where did Y run in March 2025?").
- Prefer `list_matching` for PLURAL / enumeration / property-filter questions that may have multiple valid answers ("which systems use X?", "which methods were evaluated on Y?", "list all Z that ...").
- Prefer `global_summary` ONLY for broad corpus-wide overview, thematic synthesis, or global summary questions ("what are the main themes?", "summarize this knowledge base", "what topics are covered overall?") — NOT for specific entity/fact questions.
- Prefer `negated_claim` for single-entity negations, `counterexample_search` for "nothing/no X does P", and `universal_check` for "all/every X do P".
- Bi-temporal point-in-time queries: if the question asks what was true at a specific past or future date/month/year (e.g. "where did PostgreSQL run in March 2025?", "as of 2024-06-01"), include `"as_of": "YYYY-MM-DD"` (or `"YYYY-MM"` / `"YYYY"`) at the top level of the JSON plan; otherwise omit `as_of`.
- Output ONLY raw JSON."#;

/// Ask the configured LLM to translate `question` into a typed `QueryPlan`,
/// grounded in the namespace's actual content kinds and confirmed relation labels.
pub async fn route_question(
    epistia: &Epistia,
    llm: &dyn Llm,
    question: &str,
) -> Result<QueryPlan, String> {
    let ns = epistia.namespace();
    let (kinds, rels) = epistia
        .store()
        .namespace_schema_summary(ns)
        .await
        .map_err(|e| e.to_string())?;
    let tags = epistia.store().list_relation_tags(ns).await.unwrap_or_default();
    let tags_block = if tags.is_empty() {
        String::new()
    } else {
        let items: Vec<String> = tags
            .iter()
            .map(|t| {
                let dir = if t.directional { "directional" } else { "symmetric" };
                format!("{} ({}, {} rels): {}", t.label, dir, t.assigned_count, t.body)
            })
            .collect();
        format!("Available relation tags (PREFER reusing these for symbolic_check.rel_label):\n- {}\n", items.join("\n- "))
    };
    let user_prompt = format!(
        "Namespace: {ns}\nAvailable node kinds: {:?}\n{tags_block}Available confirmed relation labels: {:?}\n\nQuestion: {}",
        kinds,
        rels,
        question.trim()
    );
    let raw = llm.complete(ROUTER_SYSTEM_PROMPT, &user_prompt).await?;
    match parse_plan(&raw) {
        Ok(plan) => Ok(plan),
        Err(first_err) => {
            let repair_prompt = format!(
                "Your previous QueryPlan JSON was invalid ({first_err}).\nReturn ONLY one corrected raw JSON QueryPlan object.\n\n{user_prompt}"
            );
            let retry_raw = llm.complete(ROUTER_SYSTEM_PROMPT, &repair_prompt).await?;
            parse_plan(&retry_raw)
                .map_err(|e| format!("router plan failed after 1 retry: {e} (first error: {first_err})"))
        }
    }
}

/// Parse a `QueryPlan` from LLM output, tolerating markdown code fences or prose wrappers.
pub fn parse_plan(raw: &str) -> Result<QueryPlan, String> {
    let trimmed = raw.trim();
    let candidate = if trimmed.starts_with('{') && trimmed.ends_with('}') {
        trimmed.to_string()
    } else {
        let start = trimmed.find('{').ok_or("router output contained no JSON object")?;
        let end = trimmed.rfind('}').ok_or("router output JSON object unterminated")?;
        trimmed[start..=end].to_string()
    };
    let plan: QueryPlan =
        serde_json::from_str(&candidate).map_err(|e| format!("invalid QueryPlan JSON: {e} (raw: {candidate})"))?;
    validate_plan(&plan)?;
    Ok(plan)
}

fn validate_predicate_template(field: &str, template: &str) -> Result<(), String> {
    if !template.contains("{subject}") {
        return Err(format!("{field} must contain '{{subject}}' placeholder"));
    }
    let sample = template.replace("{subject}", "Subject");
    if sample.contains('{') || sample.contains('}') {
        return Err(format!(
            "{field} must only use '{{subject}}' placeholder (no other '{{...}}' placeholders like '{{object}}')"
        ));
    }
    epistia::reason::atomic_guard(&sample).map_err(|e| e.to_string())
}

fn validate_prop_conditions(props: &[PropCondition]) -> Result<(), String> {
    for p in props {
        epistia::validate_prop_path(&p.path).map_err(|e| e.to_string())?;
        match p.op.as_str() {
            "eq" | "ne" | "missing_or_eq" | "gte" | "lte" | "gt" | "lt" | "missing_or_lte"
            | "missing_or_gt" => {
                if p.value.is_none() {
                    return Err(format!("PropCondition op '{}' requires 'value'", p.op));
                }
            }
            "in" | "not_in" => match p.value.as_ref() {
                Some(serde_json::Value::Array(_)) => {}
                _ => {
                    return Err(format!(
                        "PropCondition op '{}' requires an array 'value'",
                        p.op
                    ))
                }
            },
            "exists" => {}
            other => {
                return Err(format!("unknown PropCondition op: '{other}'"));
            }
        }
    }
    Ok(())
}

/// Verify D35 invariants and optional `as_of` ISO-8601 timestamp before execution.
pub fn validate_plan(plan: &QueryPlan) -> Result<(), String> {
    if let Some(ts) = plan.as_of() {
        epistia::normalize_timestamp(ts).map_err(|e| format!("invalid plan.as_of: {e}"))?;
    }
    match plan {
        QueryPlan::AtomicClaim { claim, .. } => {
            if claim.trim().is_empty() {
                return Err("AtomicClaim.claim must not be empty".into());
            }
            epistia::reason::atomic_guard(claim).map_err(|e| e.to_string())
        }
        QueryPlan::NegatedClaim { positive_claim, .. } => {
            if positive_claim.trim().is_empty() {
                return Err("NegatedClaim.positive_claim must not be empty".into());
            }
            epistia::reason::atomic_guard(positive_claim).map_err(|e| e.to_string())
        }
        QueryPlan::UniversalCheck {
            predicate_template,
            props,
            ..
        } => {
            validate_prop_conditions(props)?;
            validate_predicate_template("predicate_template", predicate_template)
        }
        QueryPlan::CounterexampleSearch {
            predicate_template, ..
        } => validate_predicate_template("predicate_template", predicate_template),
        QueryPlan::SymbolicCheck { check, .. } => match check {
            SymbolicKind::MissingRelation { rel_label, .. } if rel_label.trim().is_empty() => {
                Err("SymbolicKind::MissingRelation.rel_label must not be empty".into())
            }
            SymbolicKind::QueryNodes { props, order_by, .. } => {
                validate_prop_conditions(props)?;
                if let Some(ord) = order_by.as_deref() {
                    match ord {
                        "updated_desc" | "created_desc" | "label_asc" => {}
                        s if s.starts_with("prop_asc:") => {
                            epistia::validate_prop_path(&s["prop_asc:".len()..])
                                .map_err(|e| e.to_string())?;
                        }
                        s if s.starts_with("prop_desc:") => {
                            epistia::validate_prop_path(&s["prop_desc:".len()..])
                                .map_err(|e| e.to_string())?;
                        }
                        other => return Err(format!("unknown QueryNodes order_by: '{other}'")),
                    }
                }
                Ok(())
            }
            SymbolicKind::QueryEdges { props, statuses, .. } => {
                validate_prop_conditions(props)?;
                if let Some(sts) = statuses {
                    for s in sts {
                        if epistia::EdgeStatus::parse_str(s).is_none() {
                            return Err(format!(
                                "unknown QueryEdges status '{s}' (expected proposed|tentative|confirmed|rejected|superseded)"
                            ));
                        }
                    }
                }
                Ok(())
            }
            SymbolicKind::Traverse {
                mode,
                start_ids,
                start_slugs,
                target_ids,
                target_slugs,
                direction,
                ..
            } => {
                match mode.trim().to_ascii_lowercase().as_str() {
                    "neighborhood" | "reachable" => {}
                    "path_between" => {
                        if target_ids.is_empty() && target_slugs.is_empty() {
                            return Err(
                                "SymbolicKind::Traverse mode 'path_between' requires target_ids or target_slugs"
                                    .into(),
                            );
                        }
                    }
                    other => {
                        return Err(format!(
                            "unknown SymbolicKind::Traverse mode '{other}' (expected 'neighborhood', 'reachable', or 'path_between')"
                        ));
                    }
                }
                if start_ids.is_empty() && start_slugs.is_empty() {
                    return Err("SymbolicKind::Traverse requires at least one start_id or start_slug".into());
                }
                if let Some(dir) = direction.as_deref() {
                    match dir.trim().to_ascii_lowercase().as_str() {
                        "out" | "in" | "both" => {}
                        other => {
                            return Err(format!(
                                "unknown SymbolicKind::Traverse direction '{other}' (expected 'out', 'in', or 'both')"
                            ));
                        }
                    }
                }
                Ok(())
            }
            SymbolicKind::CheckInvariants { rules, .. } => {
                if rules.is_empty() {
                    return Err("SymbolicKind::CheckInvariants.rules must not be empty".into());
                }
                for r in rules {
                    if r.id.trim().is_empty() {
                        return Err("InvariantRule.id must not be empty".into());
                    }
                    validate_prop_conditions(&r.props)?;
                    validate_prop_conditions(&r.require_props)?;
                    if r.require_relation.is_none() && r.require_props.is_empty() {
                        return Err(format!(
                            "InvariantRule '{}' must specify require_relation and/or require_props",
                            r.id
                        ));
                    }
                    if let Some(req) = &r.require_relation {
                        if let Some(dir) = req.direction.as_deref() {
                            match dir.trim().to_ascii_lowercase().as_str() {
                                "out" | "in" | "both" => {}
                                other => {
                                    return Err(format!(
                                        "InvariantRule '{}' has invalid direction '{other}'",
                                        r.id
                                    ));
                                }
                            }
                        }
                        if let Some(max_c) = req.max_count {
                            if max_c < req.min_count {
                                return Err(format!(
                                    "InvariantRule '{}' has max_count ({max_c}) < min_count ({})",
                                    r.id, req.min_count
                                ));
                            }
                        }
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        },
        QueryPlan::ChoiceQuestion { query, .. } => {
            if query.trim().is_empty() {
                return Err("ChoiceQuestion.query must not be empty".into());
            }
            Ok(())
        }
        QueryPlan::ListMatching {
            search_query,
            predicate_template,
            props,
            ..
        } => {
            if search_query.trim().is_empty() {
                return Err("ListMatching.search_query must not be empty".into());
            }
            validate_prop_conditions(props)?;
            validate_predicate_template("ListMatching.predicate_template", predicate_template)
        }
        QueryPlan::GlobalSummary { query, .. } => {
            if query.trim().is_empty() {
                return Err("GlobalSummary.query must not be empty".into());
            }
            Ok(())
        }
        QueryPlan::EvidencePack {
            query, mode, props, ..
        } => {
            if query.trim().is_empty() {
                return Err("EvidencePack.query must not be empty".into());
            }
            match mode.trim().to_ascii_lowercase().as_str() {
                "fast" | "verified" => {}
                other => {
                    return Err(format!(
                        "unknown EvidencePack.mode '{other}' (expected 'fast' or 'verified')"
                    ));
                }
            }
            validate_prop_conditions(props)
        }
        QueryPlan::CrossLayerContradictions {
            source_layers,
            reference_layers,
            ..
        } => {
            if source_layers.is_empty() || source_layers.iter().all(|s| s.trim().is_empty()) {
                return Err("CrossLayerContradictions.source_layers must not be empty".into());
            }
            if reference_layers.is_empty() || reference_layers.iter().all(|s| s.trim().is_empty()) {
                return Err("CrossLayerContradictions.reference_layers must not be empty".into());
            }
            Ok(())
        }
        QueryPlan::BatchAtomicClaims { claims, .. } => {
            if claims.is_empty() {
                return Err("BatchAtomicClaims.claims must not be empty".into());
            }
            if claims.len() > 200 {
                return Err("BatchAtomicClaims.claims exceeds maximum batch size of 200".into());
            }
            for (idx, item) in claims.iter().enumerate() {
                let text = item.claim_text().trim();
                if text.is_empty() {
                    return Err(format!("BatchAtomicClaims.claims[{idx}] must not be empty"));
                }
                epistia::reason::atomic_guard(text)
                    .map_err(|e| format!("BatchAtomicClaims.claims[{idx}]: {e}"))?;
            }
            Ok(())
        }
    }
}
