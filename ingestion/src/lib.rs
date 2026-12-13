//! Epistia Ingestion (v0.5) — Graph-Aware Incremental Markdown Ingestion.
//!
//! Knowledge-Graph-First design (Epistia - Ingestion.md v0.5):
//! - Epistia is a knowledge graph with provenance references, NOT a RAG chunk store.
//! - Normal Markdown documents are read in **one single pass**; large books/papers
//!   are split on logical Markdown section boundaries (`#`/`##`) purely as a
//!   context-window fallback (`units.rs`).
//! - Before extracting each reading unit (chapter or paper), a deterministic
//!   **3-Track Graph-Context Selector** (`context.rs`: lexical label scan +
//!   multi-anchor hybrid recall + previous-unit working memory & 1-hop edges)
//!   injects the relevant slice of the *already-existing* graph.
//! - Each unit is persisted **immediately** via pure `epistia` core (atomic
//!   embed-first `add_nodes`, quote-anchored `mention` spans, `(rel_label, rel_body)`
//!   safe relation reuse, and `edge.evidence.{note,section,quote}`), so Chapter 2
//!   automatically builds on Chapter 1 and Paper 2 automatically builds on Paper 1.
//! - Document format conversion (PDF/DOCX/HTML -> Markdown) belongs in a separate
//!   converter module; `epistia-ingest` stays pure Markdown-in.

pub mod communities;
pub mod context;
pub mod extract;
pub mod llm;
pub mod materialize;
pub mod memory;
pub mod structured;
pub mod temporal;
pub mod triage;
pub mod units;

pub use communities::{
    build_community_summaries, CommunitySummaryEntry, SummaryBuildOpts, SummaryBuildReport,
    DEFAULT_SUMMARIES_LAYER,
};

pub use context::{select_context, ContextEdge, ContextNode, ContextOpts, GraphContext};
pub use extract::{
    extract_memory_note, extract_unit, extract_unit_with_passes, find_quote_span, parse_extraction,
    ExtractedEdge, ExtractedNode, Extraction,
};
pub use llm::{
    build_llm, is_llm_fallback_eligible, is_local_endpoint, FallbackLlm, Llm, LlmConfig,
    OpenAiCompatLlm, DEFAULT_LLM_MODEL, DEFAULT_LLM_URL,
};
pub use materialize::{
    materialize_nodes, materialize_nodes_with_progress, MaterializeOpts, MaterializeProgress,
    MaterializeReport,
};
pub use memory::{
    remember_note, remember_structured, RelatedNodeSuggestion, RememberContradictionRecord,
    RememberEdgeInput, RememberEntailmentRecord, RememberNodeInput, RememberNodeRef,
    RememberNoteOpts, RememberNoteReport, RememberReport, RememberStructuredOpts,
    SemanticMergeRecord, DEFAULT_BORDERLINE_DEDUP_FLOOR, DEFAULT_RELATED_COSINE_FLOOR,
};
pub use structured::{
    detect_input_kind, evaluate_structured_nodes, ingest_structured, InputKind,
    StructuredEvalMode, StructuredEvalReport, StructuredFormat, StructuredIngestOpts,
    StructuredIngestReport,
};
pub use temporal::{
    format_temporal_anchors, resolve_relative_dates, ResolvedRelativeDate, SimpleDate,
};
pub use triage::{
    node_content_hash, promote_nodes, scope_context_hash, triage_nodes,
    triage_nodes_with_progress, NodeTriageDecision, TriageMode, TriageOpts, TriageProgress,
    TriageReport, TriageTier,
};
pub use units::{
    detect_document_language, normalize_language_label, split_reading_units,
    split_reading_units_semantic, ReadingUnit, DEFAULT_MAX_UNIT_CHARS,
};

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use epistia::{AnswerValue, Epistia, Edge, EdgeStatus, Gate, Node, Questions, ReasonOpts};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// Default cosine similarity threshold for general multi-word semantic node deduplication
/// during ingestion (Mem0g-inspired node resolution). Nodes sharing an identical substantive
/// label core (e.g. `LOCOMO Benchmark` <-> `LOCOMO Dataset`, `Personalized PageRank` <->
/// `Personalized PageRank Algorithm`) or exact acronym use a calibrated lower confirmation
/// floor (`(thresh - 0.28).max(0.58)`) because `node_vec` embeds `label + body` across
/// different source contexts. Set to `None` or `<= 0.0` to disable.
pub const DEFAULT_SEMANTIC_DEDUP_THRESHOLD: f32 = 0.88;

/// Default cosine similarity threshold for reusing an existing `kind='relation'` node
/// that has the EXACT same normalized `rel_label` (e.g. `uses`) and a semantically
/// equivalent general `rel_body`, preventing dozens of duplicate relation nodes from
/// minor LLM phrasing differences while preserving genuine homonyms.
pub const DEFAULT_RELATION_REUSE_THRESHOLD: f32 = 0.75;

#[derive(Debug, Clone)]
pub struct IngestOpts {
    /// Maximum characters per logical reading unit (default 4,500).
    pub max_unit_chars: usize,
    /// Use embedding-guided semantic boundary splitting on oversized sections & heading-less
    /// documents when an embedder is configured (default `true`; falls back to structural split).
    pub semantic_chunking: bool,
    /// Number of extraction passes per unit (1 = single pass, 2+ = add completeness-gleaning passes).
    pub passes: usize,
    /// Skip documents whose exact payload `sha256` is already in this namespace (default true).
    pub skip_unchanged: bool,
    /// Cosine similarity threshold (`0.0..=1.0`) for semantic node deduplication against
    /// existing content nodes in `node_vec` (default `Some(0.88)`). `None` disables it.
    pub semantic_dedup_threshold: Option<f32>,
    /// Cosine similarity threshold (`0.0..=1.0`) for same-label semantic relation reuse
    /// (default `Some(0.75)`). `None` disables it (falls back to exact `(label, body)`).
    pub relation_reuse_threshold: Option<f32>,
    /// Optional document reference date (ISO-8601, e.g. `"2025-04-28"`) injected into the
    /// extractor context to anchor explicit relative time ranges for bi-temporal edges.
    pub reference_date: Option<String>,
    /// Optional explicit output language override (e.g. `"en"`, `"nl"`, `"German"`, `"Japanese"`).
    /// When `None` or `"auto"`, Epistia detects the source document's language automatically.
    pub language: Option<String>,
    /// Target overlay layer for newly created content nodes and edges (default `"base"`).
    pub layer: String,
    /// Bounded intra-document LLM extraction concurrency (default `1` — strictly sequential,
    /// safe for local single-GPU servers). When `> 1`, Unit 1 runs first as a context anchor,
    /// and Units `2..M` execute in parallel waves of `concurrency` followed by sequential
    /// ordered SQLite persistence after each wave.
    pub concurrency: usize,
    /// When `true` (default) and a judge is configured, verify every cross-document
    /// entity merge (both exact-label and semantic KNN matches against nodes from other
    /// sources) in C1-batched single-pass `noul` calls rather than blindly merging.
    /// Prevents document-local artifacts (e.g. `Appendix A`, `Bijlage 1`, `Section 2`)
    /// and analogous components of distinct systems from bleeding across documents,
    /// without relying on hardcoded language-specific string lists.
    pub judge_cross_doc_dedup: bool,
    /// Allow self-loop edges (`src == dst`) during ingestion (default `false`: self-loops
    /// are deterministically skipped as graph topology noise).
    pub allow_self_loops: bool,
    /// Graph-context selector parameters.
    pub context: ContextOpts,
    /// Emit concise per-unit progress lines to stderr.
    pub verbose: bool,
}

impl Default for IngestOpts {
    fn default() -> Self {
        Self {
            max_unit_chars: DEFAULT_MAX_UNIT_CHARS,
            semantic_chunking: true,
            passes: 1,
            skip_unchanged: true,
            semantic_dedup_threshold: Some(DEFAULT_SEMANTIC_DEDUP_THRESHOLD),
            relation_reuse_threshold: Some(DEFAULT_RELATION_REUSE_THRESHOLD),
            reference_date: None,
            language: None,
            layer: epistia::DEFAULT_LAYER.to_string(),
            concurrency: 1,
            judge_cross_doc_dedup: true,
            allow_self_loops: false,
            context: ContextOpts::default(),
            verbose: true,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IngestReport {
    pub source_id: String,
    pub uri: String,
    pub skipped_unchanged: bool,
    pub units_total: usize,
    pub units_succeeded: usize,
    pub units_failed: usize,
    pub nodes_created: usize,
    pub nodes_reused: usize,
    #[serde(default)]
    pub nodes_semantically_merged: usize,
    #[serde(default)]
    pub cross_doc_merges_approved: usize,
    #[serde(default)]
    pub cross_doc_merges_rejected: usize,
    pub relations_created: usize,
    pub relations_reused: usize,
    #[serde(default)]
    pub relations_semantically_reused: usize,
    pub edges_proposed: usize,
    #[serde(default)]
    pub edges_corroborated: usize,
    #[serde(default)]
    pub edges_synonym_corroborated: usize,
    pub edges_deduped: usize,
    #[serde(default)]
    pub edges_self_loop_skipped: usize,
    pub edges_dropped: usize,
    pub mentions_recorded: usize,
    pub proposed_edge_ids: Vec<String>,
    #[serde(default)]
    pub corroborated_edge_ids: Vec<String>,
    #[serde(default)]
    pub touched_node_ids: Vec<String>,
    #[serde(default)]
    pub updated_from_source_id: Option<String>,
    #[serde(default)]
    pub units_skipped_unchanged: usize,
    #[serde(default)]
    pub evidence_invalidated: usize,
    #[serde(default)]
    pub edges_superseded: usize,
    #[serde(default)]
    pub edges_recomputed: usize,
    pub errors: Vec<String>,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VerifyReport {
    pub edges_checked: usize,
    pub confirmed: usize,
    pub rejected: usize,
    pub proposed_flagged: usize,
    pub contradictions_checked: usize,
    pub contradictions_recorded: usize,
    pub margin_used: f32,
    pub duration_ms: u64,
    #[serde(default)]
    pub entailments: Vec<RememberEntailmentRecord>,
    #[serde(default)]
    pub contradictions: Vec<RememberContradictionRecord>,
}

pub(crate) fn norm_key(s: &str) -> String {
    s.trim().to_lowercase()
}

/// Normalize a relation label to snake_case and strip safe active-voice trailing
/// prepositions (`_with`, `_to`, `_into`, `_onto`, `_against`, `_upon`) when the
/// verb stem is >= 4 chars so surface variants like `combines` vs `combines_with`
/// or `compares` vs `compares_to` map to the same stem.
/// Passive/directional prepositions (`_by`, `_of`, `_from`) are NEVER stripped
/// so opposite-direction pairs (`used_by` vs `uses`, `part_of` vs `contains`) never collide.
pub fn canonical_active_rel_stem(label: &str) -> String {
    let norm = label
        .trim()
        .to_ascii_lowercase()
        .replace(['-', ' '], "_");
    let collapsed: String = norm
        .split('_')
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("_");
    if collapsed.ends_with("_by") || collapsed.ends_with("_of") || collapsed.ends_with("_from") {
        return collapsed;
    }
    for suffix in ["_with", "_to", "_into", "_onto", "_against", "_upon"] {
        if let Some(stem) = collapsed.strip_suffix(suffix) {
            if stem.len() >= 4 {
                return stem.to_string();
            }
        }
    }
    collapsed
}

fn is_passive_rel_label(label: &str) -> bool {
    let norm = label.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    norm.ends_with("_by") || norm.starts_with("is_") && norm.contains("_by")
}

/// Default cosine similarity threshold for direct same-endpoint relation synonym
/// corroboration (without requiring a judge call).
const DIRECT_SYNONYM_COSINE: f32 = 0.86;
/// Lower cosine band where Kev P5 (`same_relation`) verifies synonymy on same-endpoint edges.
const JUDGE_SYNONYM_COSINE: f32 = 0.76;

/// Check whether `(src, dst)` already has an existing non-rejected edge whose
/// relation is a surface active-verb variant or semantic/P5 synonym of `(rel_label, rel_body)`.
/// Respects Q10 inverse guards and passive/active directionality.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn find_synonym_edge_for_corroboration(
    c: &Epistia,
    src: &str,
    dst: &str,
    rel_label: &str,
    rel_body: &str,
    rel_vec_cache: &mut HashMap<(String, String), Vec<f32>>,
    existing_rel_vecs: &mut Option<HashMap<String, Vec<f32>>>,
) -> Result<Option<epistia::ExistingEdgeMatch>, String> {
    let ns = c.namespace();
    let mut between = c
        .store()
        .edges_between(ns, src, dst)
        .await
        .map_err(|e| e.to_string())?;
    // Never corroborate onto closed/superseded or rejected historical edges.
    between.retain(|e| matches!(e.status.as_str(), "confirmed" | "tentative" | "proposed"));
    if between.is_empty() {
        return Ok(None);
    }

    let rel_ids: Vec<String> = between.iter().map(|e| e.rel_id.clone()).collect();
    let rel_nodes: HashMap<String, Node> = c
        .store()
        .nodes_by_ids(ns, &rel_ids)
        .await
        .map_err(|e| e.to_string())?
        .into_iter()
        .filter_map(|n| n.id.clone().map(|id| (id, n)))
        .collect();

    let incoming_stem = canonical_active_rel_stem(rel_label);
    let incoming_passive = is_passive_rel_label(rel_label);

    // Prefer confirmed > tentative > proposed, then highest judge_p.
    let mut ordered = between;
    ordered.sort_by(|a, b| {
        let rank = |st: &str| match st {
            "confirmed" => 0u8,
            "tentative" => 1,
            "proposed" => 2,
            _ => 3,
        };
        rank(&a.status).cmp(&rank(&b.status)).then_with(|| {
            b.judge_p
                .unwrap_or(-1.0)
                .total_cmp(&a.judge_p.unwrap_or(-1.0))
        })
    });

    // Tier A: 0-LLM surface active-verb stem match (e.g. `combines` <-> `combines_with`).
    for e in &ordered {
        let Some(rn) = rel_nodes.get(&e.rel_id) else {
            continue;
        };
        if is_passive_rel_label(&rn.label) != incoming_passive {
            continue;
        }
        if canonical_active_rel_stem(&rn.label) == incoming_stem {
            let has_human_review = e
                .evidence
                .as_deref()
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
                .and_then(|v| v.get("human_review").cloned())
                .is_some();
            return Ok(Some(epistia::ExistingEdgeMatch {
                id: e.id.clone(),
                rel_id: e.rel_id.clone(),
                status: e.status.clone(),
                judge_p: e.judge_p,
                has_human_review,
            }));
        }
    }

    // Tier B: Semantic cosine (and optional Kev P5 verification) against existing
    // relation embeddings for edges between the exact same `(src, dst)` endpoints.
    let Some(embedder) = c.embedder() else {
        return Ok(None);
    };

    if existing_rel_vecs.is_none() {
        let loaded = c
            .store()
            .relation_vectors(ns, false)
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|(id, _, _, _, vec)| (id, vec))
            .collect::<HashMap<_, _>>();
        *existing_rel_vecs = Some(loaded);
    }
    let rel_vecs = existing_rel_vecs.as_ref().unwrap();
    if rel_vecs.is_empty() {
        return Ok(None);
    }

    let cache_key = (norm_key(rel_label), norm_key(rel_body));
    let query_vec = if let Some(v) = rel_vec_cache.get(&cache_key) {
        v.clone()
    } else {
        let text = epistia::embed::embed_text(rel_label, rel_body);
        let vecs = embedder.embed(&[text]).await.map_err(|e| e.to_string())?;
        let Some(v) = vecs.into_iter().next() else {
            return Ok(None);
        };
        rel_vec_cache.insert(cache_key, v.clone());
        v
    };

    // Find highest-cosine candidate relation among existing `(src, dst)` edges.
    let mut best: Option<(&epistia::EdgeRow, &Node, f32)> = None;
    for e in &ordered {
        let Some(rn) = rel_nodes.get(&e.rel_id) else {
            continue;
        };
        if is_passive_rel_label(&rn.label) != incoming_passive {
            continue;
        }
        let Some(ev) = rel_vecs.get(&e.rel_id) else {
            continue;
        };
        let sim = cosine_sim(&query_vec, ev);
        if sim >= JUDGE_SYNONYM_COSINE && best.as_ref().is_none_or(|(_, _, b)| sim > *b) {
            best = Some((e, rn, sim));
        }
    }

    let Some((cand_edge, cand_rel, sim)) = best else {
        return Ok(None);
    };

    // Q10 inverse guard: never collapse if an existing relation node with this label
    // is already recorded as an inverse of `cand_edge.rel_id`.
    if let Ok(Some(in_rel_id)) = c.store().find_relation_by_label(ns, rel_label).await {
        if let Ok(invs) = c.store().inverse_ids(ns, &cand_edge.rel_id).await {
            if invs.iter().any(|x| x == &in_rel_id) {
                return Ok(None);
            }
        }
    }

    let accepted = if sim >= DIRECT_SYNONYM_COSINE {
        true
    } else if c.judge_provider().is_some() {
        // Kev P5 check: verify same directed relation meaning before corroborating.
        let state = json!({
            "existing_relation": { "label": cand_rel.label, "body": cand_rel.body },
            "incoming_relation": { "label": rel_label, "body": rel_body },
        });
        let q = epistia::Questions::new().noul(
            "same_rel",
            format!(
                "Do '{}' ({}) and '{}' ({}) express the same directed relation from subject to object (synonymous predicates, not inverses or distinct meanings)?",
                cand_rel.label, cand_rel.body, rel_label, rel_body
            ),
        );
        match c
            .judge_with(
                state,
                q,
                ReasonOpts {
                    margin: c.default_margin(),
                    ..Default::default()
                },
            )
            .await
        {
            Ok(jud) => jud
                .answers
                .get("same_rel")
                .is_some_and(|a| a.gate == Gate::Accepted && matches!(a.value, AnswerValue::Bool(true))),
            Err(_) => false,
        }
    } else {
        false
    };

    if accepted {
        let has_human_review = cand_edge
            .evidence
            .as_deref()
            .and_then(|s| serde_json::from_str::<Value>(s).ok())
            .and_then(|v| v.get("human_review").cloned())
            .is_some();
        Ok(Some(epistia::ExistingEdgeMatch {
            id: cand_edge.id.clone(),
            rel_id: cand_edge.rel_id.clone(),
            status: cand_edge.status.clone(),
            judge_p: cand_edge.judge_p,
            has_human_review,
        }))
    } else {
        Ok(None)
    }
}

pub(crate) fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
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
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

/// Only allow semantic merging between nodes sharing the same coarse structural role:
/// subjects (`topic` / legacy `entity` / `concept` / `event`) merge with subjects;
/// statements (`claim` / legacy `fact`) merge with statements; `document` with `document`.
/// Never merge a standalone `claim`/`fact` into a `topic`/`entity`/`concept`.
pub fn kinds_compatible_for_merge(a: &str, b: &str) -> bool {
    epistia::structural_role(a) == epistia::structural_role(b)
}

/// Extract version/numeric tokens (tokens containing at least one ASCII digit,
/// preserving decimals like `3.5` or `1.14` and version suffixes like `4o`, `8b`, `mem0g`).
pub(crate) fn digit_bearing_tokens(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = s.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        let is_decimal_dot = ch == '.'
            && i > 0
            && i + 1 < chars.len()
            && chars[i - 1].is_ascii_digit()
            && chars[i + 1].is_ascii_digit();
        if ch.is_alphanumeric() || is_decimal_dot {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            if cur.chars().any(|c| c.is_ascii_digit()) {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if !cur.is_empty() && cur.chars().any(|c| c.is_ascii_digit()) {
        out.push(cur);
    }
    out
}

fn alpha_tokens(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_lowercase())
        .collect()
}

fn is_generic_merge_word(w: &str) -> bool {
    matches!(
        w,
        "the"
            | "and"
            | "for"
            | "with"
            | "from"
            | "that"
            | "this"
            | "into"
            | "over"
            | "system"
            | "method"
            | "model"
            | "framework"
            | "algorithm"
            | "dataset"
            | "benchmark"
            | "paper"
            | "approach"
            | "architecture"
            | "engine"
            | "server"
            | "service"
            | "database"
            | "tool"
            | "library"
            | "metric"
            | "task"
            | "pipeline"
            | "module"
            | "component"
    )
}

fn camel_initials(s: &str) -> String {
    let mut initials = String::new();
    let mut prev_alnum = false;
    let mut prev_lower = false;
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            if !prev_alnum || (prev_lower && ch.is_uppercase()) {
                initials.push(ch.to_ascii_lowercase());
            }
            prev_alnum = true;
            prev_lower = ch.is_lowercase();
        } else {
            prev_alnum = false;
            prev_lower = false;
        }
    }
    initials
}

fn is_acronym_match(a: &str, b: &str) -> bool {
    let ta = alpha_tokens(a);
    let tb = alpha_tokens(b);
    let check = |short_toks: &[String], long_raw: &str, long_toks: &[String]| -> bool {
        if short_toks.len() != 1 || long_toks.len() < 2 {
            return false;
        }
        let short = &short_toks[0];
        if short.len() < 2 || short.len() > 6 {
            return false;
        }
        let word_inits: String = long_toks.iter().filter_map(|t| t.chars().next()).collect();
        if word_inits == *short {
            return true;
        }
        camel_initials(long_raw) == *short
    };
    check(&ta, b, &tb) || check(&tb, a, &ta)
}

fn is_variant_qualifier(w: &str) -> bool {
    matches!(
        w,
        "mini"
            | "nano"
            | "micro"
            | "tiny"
            | "small"
            | "medium"
            | "large"
            | "pro"
            | "plus"
            | "ultra"
            | "lite"
            | "light"
            | "max"
            | "turbo"
            | "flash"
            | "base"
            | "chat"
            | "instruct"
            | "preview"
            | "alpha"
            | "beta"
            | "low"
            | "high"
            | "full"
            | "local"
            | "global"
            | "hybrid"
            | "naive"
            | "mix"
            | "variant"
            | "ablation"
            | "hot"
            | "cold"
    )
}

pub(crate) fn variant_qualifiers(s: &str) -> HashSet<String> {
    alpha_tokens(s)
        .into_iter()
        .filter(|t| is_variant_qualifier(t))
        .collect()
}

fn substantive_tokens(s: &str) -> HashSet<String> {
    alpha_tokens(s)
        .into_iter()
        .filter(|t| t.len() >= 3 && !is_generic_merge_word(t))
        .collect()
}

/// Calibrated 3-tier safety & threshold check for semantic node deduplication:
/// - Always blocks incompatible kinds, mismatched version/numeric tokens (`GPT-3.5` vs
///   `GPT-4o` even at cosine 0.97, `Mem0` vs `Mem0g`, `LoCoMo (2024)` vs `LOCOMO Benchmark`),
///   and unrelated single-token entities (`Mimir` vs `PostgreSQL`).
/// - **Tier A (`(thresh - 0.28).max(0.58)`):** identical substantive label core
///   (e.g. `LOCOMO Benchmark` <-> `LOCOMO Dataset`, `Personalized PageRank` <->
///   `Personalized PageRank Algorithm`) or exact acronym (`PPR` <-> `Personalized PageRank`).
/// - **Tier B (`(thresh - 0.20).max(0.68)`):** shared substantive core with at most 1 extra
///   modifier word (e.g. `Leiden Community Algorithm` <-> `Leiden Algorithm`).
/// - **Tier C (`thresh`, default `0.88`):** multi-word paraphrases with very high similarity.
pub fn should_semantically_merge(
    label_a: &str,
    kind_a: &str,
    label_b: &str,
    kind_b: &str,
    cosine: f32,
    thresh: f32,
) -> bool {
    if !kinds_compatible_for_merge(kind_a, kind_b) {
        return false;
    }
    let na = norm_key(label_a);
    let nb = norm_key(label_b);
    if na == nb {
        return true;
    }
    // Guard 1: never merge when digit-bearing/version tokens differ
    // (blocks GPT-4 vs GPT-3.5, GPT-3.5 vs GPT-4o, Mem0 vs Mem0g, LoCoMo 2024 vs LOCOMO Benchmark).
    if digit_bearing_tokens(label_a) != digit_bearing_tokens(label_b) {
        return false;
    }

    // Guard 1b: never merge when model/system variant qualifiers differ
    // (blocks GPT-4o vs GPT-4o-mini, LightRAG vs LightRAG -Low Variant, Llama-3 vs Llama-3-Instruct).
    if variant_qualifiers(label_a) != variant_qualifiers(label_b) {
        return false;
    }

    let ta = alpha_tokens(label_a);
    let tb = alpha_tokens(label_b);
    if ta.is_empty() || tb.is_empty() {
        return false;
    }

    // Guard 2: two distinct single-token names (e.g. `Mimir` vs `PostgreSQL`, `Kev` vs `Jev`)
    // never merge unless they are trivial singular/plural variants.
    if ta.len() == 1 && tb.len() == 1 {
        let sa = &ta[0];
        let sb = &tb[0];
        let trivial = sa == sb
            || (sa.len() >= 4 && format!("{sa}s") == *sb)
            || (sb.len() >= 4 && format!("{sb}s") == *sa);
        return trivial && cosine >= (thresh - 0.28).max(0.58);
    }

    let tier_a_floor = (thresh - 0.28).max(0.58).min(thresh);
    let tier_b_floor = (thresh - 0.20).max(0.68).min(thresh);

    // Tier A1: exact acronym <-> expanded phrase (e.g. `PPR` <-> `Personalized PageRank`).
    if is_acronym_match(label_a, label_b) {
        return cosine >= tier_a_floor;
    }

    let set_a = substantive_tokens(label_a);
    let set_b = substantive_tokens(label_b);
    if !set_a.is_empty() && !set_b.is_empty() {
        // Tier A2: identical substantive non-generic tokens
        // (e.g. `LOCOMO Benchmark` <-> `LOCOMO Dataset`, `Personalized PageRank` <-> `Personalized PageRank Algorithm`).
        if set_a == set_b {
            return cosine >= tier_a_floor;
        }
        // Tier B: one substantive set is a subset of the other with <= 1 extra modifier token
        // (e.g. `Leiden Algorithm` <-> `Leiden Community Algorithm`), preventing broad concept drift.
        let shared = set_a.intersection(&set_b).count();
        let sym_diff = set_a.symmetric_difference(&set_b).count();
        if shared >= 1 && (set_a.is_subset(&set_b) || set_b.is_subset(&set_a)) && sym_diff <= 1 {
            return cosine >= tier_b_floor;
        }
    }

    // Tier C: multi-word paraphrases with very high semantic similarity
    ta.len() >= 2 && tb.len() >= 2 && cosine >= thresh
}

/// Backward-compatible label-only guard check at the default threshold.
pub fn labels_safe_to_merge(a: &str, b: &str, cosine: f32) -> bool {
    should_semantically_merge(a, "entity", b, "entity", cosine, DEFAULT_SEMANTIC_DEDUP_THRESHOLD)
}

/// Persist one unit's extracted nodes & edges incrementally into `Epistia`
/// (with default semantic node deduplication threshold `0.90`).
pub async fn persist_unit_extraction(
    c: &Epistia,
    source_id: &str,
    markdown: &str,
    unit: &ReadingUnit,
    ex: &Extraction,
    report: &mut IngestReport,
) -> Result<Vec<String>, String> {
    persist_unit_extraction_with_dedup(
        c,
        source_id,
        markdown,
        unit,
        ex,
        report,
        Some(DEFAULT_SEMANTIC_DEDUP_THRESHOLD),
    )
    .await
}

/// Persist one unit's extracted nodes & edges incrementally into `Epistia`,
/// optionally running Mem0g-inspired semantic similarity node resolution before
/// minting new content nodes (one batched D32 embed call, zero double-embedding).
/// Returns the node IDs created or referenced in this unit (to seed the next
/// unit's short-term working memory).
pub async fn persist_unit_extraction_with_dedup(
    c: &Epistia,
    source_id: &str,
    markdown: &str,
    unit: &ReadingUnit,
    ex: &Extraction,
    report: &mut IngestReport,
    semantic_dedup_threshold: Option<f32>,
) -> Result<Vec<String>, String> {
    persist_unit_extraction_with_thresholds(
        c,
        source_id,
        markdown,
        unit,
        ex,
        report,
        semantic_dedup_threshold,
        Some(DEFAULT_RELATION_REUSE_THRESHOLD),
    )
    .await
}

/// Persist one unit's extracted nodes & edges with explicit thresholds for both
/// content-node semantic dedup and same-label semantic relation reuse.
#[allow(clippy::too_many_arguments)]
pub async fn persist_unit_extraction_with_thresholds(
    c: &Epistia,
    source_id: &str,
    markdown: &str,
    unit: &ReadingUnit,
    ex: &Extraction,
    report: &mut IngestReport,
    semantic_dedup_threshold: Option<f32>,
    relation_reuse_threshold: Option<f32>,
) -> Result<Vec<String>, String> {
    persist_unit_extraction_in_layer(
        c,
        source_id,
        markdown,
        unit,
        ex,
        report,
        semantic_dedup_threshold,
        relation_reuse_threshold,
        epistia::DEFAULT_LAYER,
    )
    .await
}

/// Persist one unit's extracted nodes & edges into `target_layer` (new relation
/// vocabulary nodes stay on `"base"` so deleting an overlay never breaks shared relations).
#[allow(clippy::too_many_arguments)]
pub async fn persist_unit_extraction_in_layer(
    c: &Epistia,
    source_id: &str,
    markdown: &str,
    unit: &ReadingUnit,
    ex: &Extraction,
    report: &mut IngestReport,
    semantic_dedup_threshold: Option<f32>,
    relation_reuse_threshold: Option<f32>,
    target_layer: &str,
) -> Result<Vec<String>, String> {
    let mut doc_entity_ids: HashMap<(String, String), String> = HashMap::new();
    let mut cross_doc_cache: CrossDocMergeCache = HashMap::new();
    persist_unit_extraction_full(
        c,
        source_id,
        markdown,
        unit,
        ex,
        report,
        semantic_dedup_threshold,
        relation_reuse_threshold,
        target_layer,
        None,
        true,
        false,
        &mut doc_entity_ids,
        &mut cross_doc_cache,
    )
    .await
}

/// Cached outcome of cross-document entity dedup judgement: `(merge, judge_p, decision_id)`.
type CrossDocMergeDecision = (bool, Option<f64>, Option<String>);
type CrossDocMergeCache = HashMap<(String, String), CrossDocMergeDecision>;

struct CrossDocMergeCandidate {
    key: String,
    node: Node,
    quotes: Vec<Option<String>>,
    existing_id: String,
    existing_label: String,
    existing_kind: String,
    existing_body: String,
    existing_source_id: Option<String>,
    sim: f32,
    exact_label: bool,
    vec: Option<Vec<f32>>,
}

fn preview_chars(s: &str, max_chars: usize) -> String {
    let t = s.trim();
    if t.chars().count() <= max_chars {
        t.to_string()
    } else {
        let mut out: String = t.chars().take(max_chars).collect();
        out.push('…');
        out
    }
}

/// Evaluate cross-document entity merge candidates in C1-batched single-pass `noul` calls
/// using Epistia's configured decision model (0 hardcoded language/string heuristics).
/// Results are cached in `cross_doc_cache` per `(norm_incoming_label, existing_id)` across
/// all reading units of the same document.
async fn judge_cross_doc_merges(
    c: &Epistia,
    incoming_uri: &str,
    section_heading: &str,
    candidates: &[CrossDocMergeCandidate],
    cross_doc_cache: &mut CrossDocMergeCache,
) -> Vec<CrossDocMergeDecision> {
    let mut decisions: Vec<CrossDocMergeDecision> =
        vec![(false, None, None); candidates.len()];
    if candidates.is_empty() {
        return decisions;
    }
    let Some(judge) = c.judge_provider() else {
        // Offline fallback: without a judge, preserve deterministic merge behavior.
        return vec![(true, None, None); candidates.len()];
    };

    // Resolve cached decisions first and collect only unique uncached `(key, existing_id)` pairs.
    let mut to_judge_indices: Vec<usize> = Vec::new();
    let mut uncached_source_ids: Vec<String> = Vec::new();
    let mut seen_sids: HashSet<String> = HashSet::new();
    let mut seen_pairs: HashMap<(String, String), Vec<usize>> = HashMap::new();

    for (idx, cand) in candidates.iter().enumerate() {
        let ck = (cand.key.clone(), cand.existing_id.clone());
        if let Some(cached) = cross_doc_cache.get(&ck) {
            decisions[idx] = cached.clone();
            continue;
        }
        let entry = seen_pairs.entry(ck).or_default();
        if entry.is_empty() {
            to_judge_indices.push(idx);
            if let Some(sid) = cand.existing_source_id.as_ref() {
                if seen_sids.insert(sid.clone()) {
                    uncached_source_ids.push(sid.clone());
                }
            }
        }
        entry.push(idx);
    }

    if to_judge_indices.is_empty() {
        return decisions;
    }

    let sources_map = c
        .store()
        .sources_by_ids(&uncached_source_ids)
        .await
        .unwrap_or_default();
    let caps = judge.caps().await.ok();
    let max_q = caps
        .as_ref()
        .map(|cp| (cp.max_questions as usize).clamp(1, 12))
        .unwrap_or(10);
    let max_bytes = caps
        .as_ref()
        .map(epistia::judge::budget::state_budget)
        .unwrap_or(24_000);
    let ropts = ReasonOpts {
        margin: c.default_margin(),
        ..Default::default()
    };
    let ns = c.namespace();

    struct JudgeItem {
        cand_idx: usize,
        qid: String,
        prompt: String,
        pair_json: Value,
    }
    let items: Vec<JudgeItem> = to_judge_indices
        .into_iter()
        .map(|idx| {
            let cand = &candidates[idx];
            let ex_uri = cand
                .existing_source_id
                .as_deref()
                .and_then(|sid| sources_map.get(sid).map(|(u, _)| u.as_str()))
                .unwrap_or("earlier_document");
            let qid = format!("cd_{idx}");
            let pair_json = json!({
                "pair_id": qid,
                "incoming": {
                    "label": cand.node.label,
                    "kind": cand.node.kind,
                    "body": preview_chars(&cand.node.body, 280),
                    "document_uri": incoming_uri,
                    "section": preview_chars(section_heading, 140),
                },
                "existing": {
                    "label": cand.existing_label,
                    "kind": cand.existing_kind,
                    "body": preview_chars(&cand.existing_body, 280),
                    "document_uri": ex_uri,
                },
                "match_type": if cand.exact_label { "exact_label" } else { "semantic" },
                "cosine": (cand.sim * 1000.0).round() / 1000.0,
            });
            let prompt = format!(
                "For pair {qid}: Do incoming node \"{}\" (from \"{}\") and existing node \"{}\" (from \"{}\") refer to the exact same real-world entity, system, or concept across both documents—rather than being document-local structural artifacts/sections or analogous components belonging to different systems?",
                cand.node.label, incoming_uri, cand.existing_label, ex_uri
            );
            JudgeItem {
                cand_idx: idx,
                qid,
                prompt,
                pair_json,
            }
        })
        .collect();

    let mut start = 0usize;
    while start < items.len() {
        let mut end = start + 1;
        while end < items.len() && (end - start) < max_q {
            let probe: Vec<&Value> = items[start..=end].iter().map(|it| &it.pair_json).collect();
            let probe_state = json!({ "cross_document_merge_candidates": probe });
            if probe_state.to_string().len() + 512 > max_bytes {
                break;
            }
            end += 1;
        }
        let batch = &items[start..end];
        let pairs_json: Vec<&Value> = batch.iter().map(|it| &it.pair_json).collect();
        let state = json!({ "cross_document_merge_candidates": pairs_json });
        let mut qs = Questions::new();
        for it in batch {
            qs = qs.noul(it.qid.clone(), it.prompt.clone());
        }
        if let Ok(jud) = epistia::reason::ask_logged(c.store(), judge.as_ref(), ns, &state, &qs, &ropts).await {
            let did = jud.decision_id.clone();
            for it in batch {
                let ans = jud.answers.get(&it.qid);
                let approved = ans.is_some_and(|a| {
                    matches!(a.value, AnswerValue::Bool(true)) && a.gate == Gate::Accepted
                });
                let jp = ans.and_then(|a| a.probabilities.get("true").copied().map(f64::from));
                let res = (approved, jp, did.clone());
                let cand = &candidates[it.cand_idx];
                let ck = (cand.key.clone(), cand.existing_id.clone());
                cross_doc_cache.insert(ck.clone(), res.clone());
                if let Some(idxs) = seen_pairs.get(&ck) {
                    for &i in idxs {
                        decisions[i] = res.clone();
                    }
                }
            }
        } else {
            // Fail-safe on judge error: keep nodes separate rather than silently polluting hubs.
            for it in batch {
                let cand = &candidates[it.cand_idx];
                let ck = (cand.key.clone(), cand.existing_id.clone());
                cross_doc_cache.insert(ck.clone(), (false, None, None));
            }
        }
        start = end;
    }

    decisions
}

#[allow(clippy::too_many_arguments)]
async fn persist_unit_extraction_full(
    c: &Epistia,
    source_id: &str,
    markdown: &str,
    unit: &ReadingUnit,
    ex: &Extraction,
    report: &mut IngestReport,
    semantic_dedup_threshold: Option<f32>,
    relation_reuse_threshold: Option<f32>,
    target_layer: &str,
    default_valid_from: Option<&str>,
    judge_cross_doc_dedup: bool,
    allow_self_loops: bool,
    doc_entity_ids: &mut HashMap<(String, String), String>,
    cross_doc_cache: &mut CrossDocMergeCache,
) -> Result<Vec<String>, String> {
    let norm_layer = epistia::normalize_layer_name(target_layer).map_err(|e| e.to_string())?;
    let mut entity_ids: HashMap<String, String> = HashMap::new();
    let mut rel_ids: HashMap<(String, String), String> = HashMap::new();
    let mut pending_preembedded: Vec<(Node, Option<Vec<f32>>)> = Vec::new();
    let mut pending_unembedded: Vec<Node> = Vec::new();
    let mut pending_mentions: Vec<(String, i64, i64)> = Vec::new();
    let mut mention_seen: HashSet<(String, i64, i64)> = HashSet::new();
    struct PendingNewEdge {
        src: String,
        rel_id: String,
        dst: String,
        evidence_str: Option<String>,
        section: Option<String>,
        quote: Option<String>,
        note: Option<String>,
        valid_from: Option<String>,
        valid_until: Option<String>,
        props: Option<Value>,
    }
    let mut pending_edges: Vec<PendingNewEdge> = Vec::new();
    let mut pending_corroborations: Vec<(epistia::EdgeEvidenceInput, bool, Option<Value>)> =
        Vec::new();
    let mut edge_seen: HashSet<(String, String, String, String)> = HashSet::new();
    let mut touched_ids: Vec<String> = Vec::new();
    let mut touched_seen: HashSet<String> = HashSet::new();

    let mut record_mention = |nid: &str, quote: Option<&str>| {
        let (s, e) = find_quote_span(markdown, quote, unit.char_start, unit.char_end);
        let mkey = (nid.to_string(), s, e);
        if mention_seen.insert(mkey.clone()) {
            pending_mentions.push(mkey);
        }
    };

    // Pass 1: exact in-unit / same-document label match; collect unmatched candidates for
    // batched semantic deduplication AND cross-document exact-label candidates for C1-batched
    // judge verification (preventing document-local artifacts like `Appendix A` / `Bijlage 1`
    // from silently merging across distinct documents).
    let use_judge_cross_doc = judge_cross_doc_dedup && c.judge_provider().is_some();
    let incoming_uri = if report.uri.trim().is_empty() {
        source_id.to_string()
    } else {
        report.uri.clone()
    };
    let mut unmatched_content: Vec<(String, Node, Vec<Option<String>>)> = Vec::new();
    let mut unmatched_index: HashMap<String, usize> = HashMap::new();
    let mut cross_doc_candidates: Vec<CrossDocMergeCandidate> = Vec::new();
    let mut cross_doc_index: HashMap<String, usize> = HashMap::new();
    #[allow(clippy::type_complexity)]
    let mut pending_aliases: Vec<(String, String, Option<f64>, Option<String>)> = Vec::new();

    for n in &ex.nodes {
        let label = n.label.trim();
        let kind = n.kind.trim();
        // N5: extractor never emits `label` or `relation` metanodes in `nodes`
        if label.is_empty() || kind.is_empty() || kind == "label" || kind == "relation" {
            continue;
        }
        let key = norm_key(label);
        let doc_key = (key.clone(), norm_key(kind));
        if let Some(existing_id) = entity_ids.get(&key).cloned() {
            if touched_seen.insert(existing_id.clone()) {
                touched_ids.push(existing_id.clone());
            }
            record_mention(&existing_id, n.quote.as_deref());
            continue;
        }
        if let Some(&cd_idx) = cross_doc_index.get(&key) {
            cross_doc_candidates[cd_idx].quotes.push(n.quote.clone());
            continue;
        }
        // Same-document cache across units of this source (0 DB calls, 0 judge calls).
        if let Some(doc_id) = doc_entity_ids.get(&doc_key).cloned() {
            entity_ids.insert(key, doc_id.clone());
            report.nodes_reused += 1;
            if touched_seen.insert(doc_id.clone()) {
                touched_ids.push(doc_id.clone());
            }
            record_mention(&doc_id, n.quote.as_deref());
            continue;
        }
        if let Some(core_id) = c
            .find_entity(label, Some(kind))
            .await
            .map_err(|e| e.to_string())?
        {
            let canon_id = c
                .resolve_canonical_node_id(&core_id)
                .await
                .unwrap_or(core_id);
            let existing_node = c
                .store()
                .get_node(c.namespace(), &canon_id)
                .await
                .ok()
                .flatten();
            let existing_src = existing_node
                .as_ref()
                .and_then(|en| en.source_id.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let is_cross_source = existing_src.is_some_and(|sid| sid != source_id);

            if !is_cross_source {
                // Same-source repeat or unsourced seed node: reuse directly on the same node.
                entity_ids.insert(key, canon_id.clone());
                doc_entity_ids.insert(doc_key, canon_id.clone());
                report.nodes_reused += 1;
                if touched_seen.insert(canon_id.clone()) {
                    touched_ids.push(canon_id.clone());
                }
                record_mention(&canon_id, n.quote.as_deref());
                continue;
            }

            let id = uuid::Uuid::now_v7().to_string();
            let node = Node::new(kind.to_string(), label.to_string(), n.body.trim().to_string())
                .id(&id)
                .source_id(source_id)
                .layer(&norm_layer);

            if !use_judge_cross_doc {
                // Cross-source exact match without judge: create reversible document-local node + `node_alias`.
                entity_ids.insert(key, id.clone());
                doc_entity_ids.insert(doc_key, id.clone());
                pending_unembedded.push(node);
                pending_aliases.push((id.clone(), canon_id.clone(), None, None));
                report.nodes_reused += 1;
                if touched_seen.insert(canon_id.clone()) {
                    touched_ids.push(canon_id.clone());
                }
                record_mention(&id, n.quote.as_deref());
                continue;
            }

            if let Some(en) = existing_node {
                let cd_idx = cross_doc_candidates.len();
                cross_doc_index.insert(key.clone(), cd_idx);
                cross_doc_candidates.push(CrossDocMergeCandidate {
                    key,
                    node,
                    quotes: vec![n.quote.clone()],
                    existing_id: canon_id,
                    existing_label: en.label,
                    existing_kind: en.kind,
                    existing_body: en.body,
                    existing_source_id: en.source_id,
                    sim: 1.0,
                    exact_label: true,
                    vec: None,
                });
                continue;
            }
        }

        if let Some(&idx) = unmatched_index.get(&key) {
            // Repeated same label within the same unit's `nodes` array: queue quote for resolved id
            unmatched_content[idx].2.push(n.quote.clone());
        } else {
            let id = uuid::Uuid::now_v7().to_string();
            let node = Node::new(kind.to_string(), label.to_string(), n.body.trim().to_string())
                .id(&id)
                .source_id(source_id)
                .layer(&norm_layer);
            let idx = unmatched_content.len();
            unmatched_index.insert(key.clone(), idx);
            unmatched_content.push((key, node, vec![n.quote.clone()]));
        }
    }

    // Semantic similarity node resolution (Mem0g-inspired):
    // Embed all unmatched content nodes in ONE D32 batch call, check cosine >= threshold
    // against existing `node_vec` content nodes AND earlier accepted nodes in this unit.
    // Same-document matches merge immediately; cross-document matches are routed through
    // C1-batched judge verification when `use_judge_cross_doc` is active.
    let dedup_thresh = semantic_dedup_threshold.filter(|&t| t > 0.0 && t <= 1.0);
    if !unmatched_content.is_empty() {
        if let (Some(thresh), Some(embedder)) = (dedup_thresh, c.embedder()) {
            let texts: Vec<String> = unmatched_content
                .iter()
                .map(|(_, node, _)| c.embed_node_text(&node.label, &node.body))
                .collect();
            let vectors = embedder.embed(&texts).await.map_err(|e| e.to_string())?;
            if vectors.len() != unmatched_content.len() {
                return Err(format!(
                    "embedder returned {} vectors for {} unmatched nodes",
                    vectors.len(),
                    unmatched_content.len()
                ));
            }

            let query_floor = (thresh - 0.28).max(0.58).min(thresh);
            let mut accepted_in_batch: Vec<(String, String, String, Vec<f32>)> = Vec::new();
            for ((key, node, quotes), vec) in unmatched_content.into_iter().zip(vectors) {
                let mut best_match: Option<(String, f32, bool)> = None; // (id, sim, is_intra_unit)

                // 1) Existing DB content nodes via `node_vec` KNN + exact cosine
                if let Ok(cands) = c.nearest_content_nodes(&vec, 8, query_floor).await {
                    for (cand_id, cand_label, cand_kind, sim) in cands {
                        if should_semantically_merge(
                            &node.label,
                            &node.kind,
                            &cand_label,
                            &cand_kind,
                            sim,
                            thresh,
                        )
                            && best_match.as_ref().is_none_or(|(_, bsim, _)| sim > *bsim) {
                                best_match = Some((cand_id, sim, false));
                            }
                    }
                }

                // 2) Intra-unit dedup against earlier accepted new nodes in this batch
                for (acc_id, acc_label, acc_kind, acc_vec) in &accepted_in_batch {
                    let sim = cosine_sim(&vec, acc_vec);
                    if sim >= query_floor
                        && should_semantically_merge(
                            &node.label,
                            &node.kind,
                            acc_label,
                            acc_kind,
                            sim,
                            thresh,
                        )
                        && best_match.as_ref().is_none_or(|(_, bsim, _)| sim > *bsim) {
                            best_match = Some((acc_id.clone(), sim, true));
                        }
                }

                if let Some((canonical_id, sim, is_intra_unit)) = best_match {
                    let canon_id = if is_intra_unit {
                        canonical_id
                    } else {
                        c.resolve_canonical_node_id(&canonical_id)
                            .await
                            .unwrap_or(canonical_id)
                    };
                    let existing_node = if !is_intra_unit {
                        c.store()
                            .get_node(c.namespace(), &canon_id)
                            .await
                            .ok()
                            .flatten()
                    } else {
                        None
                    };
                    let existing_src = existing_node
                        .as_ref()
                        .and_then(|en| en.source_id.as_deref())
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    let is_cross_source = !is_intra_unit && existing_src.is_some_and(|sid| sid != source_id);

                    if !is_cross_source {
                        let doc_key = (key.clone(), norm_key(&node.kind));
                        entity_ids.insert(key, canon_id.clone());
                        doc_entity_ids.insert(doc_key, canon_id.clone());
                        report.nodes_reused += 1;
                        report.nodes_semantically_merged += 1;
                        if touched_seen.insert(canon_id.clone()) {
                            touched_ids.push(canon_id.clone());
                        }
                        for q in quotes {
                            record_mention(&canon_id, q.as_deref());
                        }
                        continue;
                    }

                    if !use_judge_cross_doc {
                        // Cross-source semantic match without judge: create reversible document-local node + `node_alias`.
                        let local_id = node
                            .id
                            .clone()
                            .unwrap_or_else(|| uuid::Uuid::now_v7().to_string());
                        let doc_key = (key.clone(), norm_key(&node.kind));
                        entity_ids.insert(key, local_id.clone());
                        doc_entity_ids.insert(doc_key, local_id.clone());
                        pending_preembedded.push((node, Some(vec)));
                        pending_aliases.push((local_id.clone(), canon_id.clone(), None, None));
                        report.nodes_reused += 1;
                        report.nodes_semantically_merged += 1;
                        if touched_seen.insert(canon_id.clone()) {
                            touched_ids.push(canon_id.clone());
                        }
                        for q in quotes {
                            record_mention(&local_id, q.as_deref());
                        }
                        continue;
                    }

                    if let Some(en) = existing_node {
                        cross_doc_candidates.push(CrossDocMergeCandidate {
                            key,
                            node,
                            quotes,
                            existing_id: canon_id,
                            existing_label: en.label,
                            existing_kind: en.kind,
                            existing_body: en.body,
                            existing_source_id: en.source_id,
                            sim,
                            exact_label: false,
                            vec: Some(vec),
                        });
                        continue;
                    }
                }

                let id = node.id.clone().unwrap_or_else(|| uuid::Uuid::now_v7().to_string());
                let doc_key = (key.clone(), norm_key(&node.kind));
                entity_ids.insert(key, id.clone());
                doc_entity_ids.insert(doc_key, id.clone());
                accepted_in_batch.push((
                    id.clone(),
                    node.label.clone(),
                    node.kind.clone(),
                    vec.clone(),
                ));
                pending_preembedded.push((node, Some(vec)));
                report.nodes_created += 1;
                if touched_seen.insert(id.clone()) {
                    touched_ids.push(id.clone());
                }
                for q in quotes {
                    record_mention(&id, q.as_deref());
                }
            }
        } else {
            for (key, node, quotes) in unmatched_content {
                let id = node.id.clone().unwrap_or_else(|| uuid::Uuid::now_v7().to_string());
                let doc_key = (key.clone(), norm_key(&node.kind));
                entity_ids.insert(key, id.clone());
                doc_entity_ids.insert(doc_key, id.clone());
                pending_unembedded.push(node);
                report.nodes_created += 1;
                if touched_seen.insert(id.clone()) {
                    touched_ids.push(id.clone());
                }
                for q in quotes {
                    record_mention(&id, q.as_deref());
                }
            }
        }
    }

    // Pass 1c: C1-batched judge verification for all staged cross-document merge candidates.
    if !cross_doc_candidates.is_empty() {
        let approvals = judge_cross_doc_merges(
            c,
            &incoming_uri,
            &unit.heading,
            &cross_doc_candidates,
            cross_doc_cache,
        )
        .await;
        for (cand, (approved, judge_p, decision_id)) in
            cross_doc_candidates.into_iter().zip(approvals)
        {
            let doc_key = (cand.key.clone(), norm_key(&cand.node.kind));
            let local_id = cand
                .node
                .id
                .clone()
                .unwrap_or_else(|| uuid::Uuid::now_v7().to_string());
            if let Some(vec) = cand.vec {
                pending_preembedded.push((cand.node, Some(vec)));
            } else {
                pending_unembedded.push(cand.node);
            }
            entity_ids.insert(cand.key, local_id.clone());
            doc_entity_ids.insert(doc_key, local_id.clone());
            let touched_id = if approved {
                // Reversible cross-document merge: link document-local node -> canonical node via `node_alias`.
                pending_aliases.push((
                    local_id.clone(),
                    cand.existing_id.clone(),
                    judge_p,
                    decision_id,
                ));
                report.nodes_reused += 1;
                report.cross_doc_merges_approved += 1;
                if !cand.exact_label {
                    report.nodes_semantically_merged += 1;
                }
                cand.existing_id
            } else {
                report.nodes_created += 1;
                report.cross_doc_merges_rejected += 1;
                local_id.clone()
            };
            if touched_seen.insert(touched_id.clone()) {
                touched_ids.push(touched_id);
            }
            for q in cand.quotes {
                record_mention(&local_id, q.as_deref());
            }
        }
    }

    // Stage validated edges and resolve their relations in two phases so unmatched
    // relations can be semantically deduplicated (same normalized `rel_label` + cosine
    // >= `relation_reuse_threshold`) in ONE batched embed call without double-embedding.
    struct StagedEdge {
        src: String,
        dst: String,
        resolved_body: String,
        rkey: (String, String),
        resolved_rel_id: Option<String>,
        evidence_str: Option<String>,
        section: Option<String>,
        quote: Option<String>,
        note: Option<String>,
        valid_from: Option<String>,
        valid_until: Option<String>,
        props: Option<Value>,
    }
    let mut staged_edges: Vec<StagedEdge> = Vec::new();
    let mut unmatched_rel_keys: Vec<((String, String), String, String)> = Vec::new();
    let mut unmatched_rel_seen: HashSet<(String, String)> = HashSet::new();
    let mut rel_vec_cache: HashMap<(String, String), Vec<f32>> = HashMap::new();
    let mut existing_rel_vecs: Option<HashMap<String, Vec<f32>>> = None;

    let lookup_doc_entity = |label: &str, doc_map: &HashMap<(String, String), String>| -> Option<String> {
        let k = norm_key(label);
        doc_map
            .iter()
            .find(|((dk, _), _)| dk == &k)
            .map(|(_, id)| id.clone())
    };

    let pending_alias_map: HashMap<String, String> = pending_aliases
        .iter()
        .map(|(a, c_id, _, _)| (a.clone(), c_id.clone()))
        .collect();

    for e in &ex.edges {
        let src = match entity_ids
            .get(&norm_key(&e.src))
            .cloned()
            .or_else(|| lookup_doc_entity(&e.src, doc_entity_ids))
        {
            Some(id) => id,
            None => match c.find_entity(&e.src, None).await.map_err(|er| er.to_string())? {
                Some(id) => {
                    entity_ids.insert(norm_key(&e.src), id.clone());
                    if touched_seen.insert(id.clone()) {
                        touched_ids.push(id.clone());
                    }
                    id
                }
                None => {
                    report.edges_dropped += 1;
                    continue;
                }
            },
        };
        let dst = match entity_ids
            .get(&norm_key(&e.dst))
            .cloned()
            .or_else(|| lookup_doc_entity(&e.dst, doc_entity_ids))
        {
            Some(id) => id,
            None => match c.find_entity(&e.dst, None).await.map_err(|er| er.to_string())? {
                Some(id) => {
                    entity_ids.insert(norm_key(&e.dst), id.clone());
                    if touched_seen.insert(id.clone()) {
                        touched_ids.push(id.clone());
                    }
                    id
                }
                None => {
                    report.edges_dropped += 1;
                    continue;
                }
            },
        };
        let rel_label = e.rel_label.trim();
        if rel_label.is_empty() {
            report.edges_dropped += 1;
            continue;
        }
        // Resolve staged/DB aliases to canonical IDs for self-loop & corroboration checks,
        // while keeping newly created edges anchored on their document-local `src`/`dst`.
        let canon_src = if let Some(cid) = pending_alias_map.get(&src) {
            cid.clone()
        } else {
            c.resolve_canonical_node_id(&src)
                .await
                .unwrap_or_else(|_| src.clone())
        };
        let canon_dst = if let Some(cid) = pending_alias_map.get(&dst) {
            cid.clone()
        } else {
            c.resolve_canonical_node_id(&dst)
                .await
                .unwrap_or_else(|_| dst.clone())
        };
        // Pure graph-topology guard: skip self-loop edges (`src == dst`) unless opted in.
        if !allow_self_loops && (src == dst || canon_src == canon_dst) {
            report.edges_self_loop_skipped += 1;
            continue;
        }

        let clean_props = extract::sanitize_edge_props(e.props.as_ref());
        let props_key = extract::canonical_props_key(clean_props.as_ref());

        // Dedup within the same unit first (scoped by `props` so distinct dataset/condition
        // edges are preserved); across documents/units, attach corroborating evidence to any
        // scope-compatible existing `(src, rel_label, dst)` edge instead of discarding it.
        let dedup_key = (
            canon_src.clone(),
            norm_key(rel_label),
            canon_dst.clone(),
            props_key,
        );
        if !edge_seen.insert(dedup_key) {
            report.edges_deduped += 1;
            continue;
        }
        let clean_note = e
            .note
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let clean_quote = e
            .quote
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let clean_section = (!unit.heading.trim().is_empty()).then(|| unit.heading.clone());

        let explicit_body = e.rel_body.as_deref().map(str::trim).filter(|s| !s.is_empty());
        let resolved_body = explicit_body.unwrap_or(rel_label);

        let existing_exact = c
            .store()
            .find_edge_by_endpoints_and_rel(c.namespace(), &canon_src, rel_label, &canon_dst)
            .await
            .map_err(|er| er.to_string())?;
        let (existing_match, via_synonym) = match existing_exact {
            Some(ex) => (Some(ex), false),
            None => {
                let syn = find_synonym_edge_for_corroboration(
                    c,
                    &canon_src,
                    &canon_dst,
                    rel_label,
                    resolved_body,
                    &mut rel_vec_cache,
                    &mut existing_rel_vecs,
                )
                .await?;
                let is_syn = syn.is_some();
                (syn, is_syn)
            }
        };

        let existing_compatible = if let Some(ex) = existing_match {
            let ex_props = c
                .store()
                .get_edge(c.namespace(), &ex.id)
                .await
                .map_err(|er| er.to_string())?
                .and_then(|row| row.props);
            if extract::edge_props_scope_compatible(ex_props.as_ref(), clean_props.as_ref()) {
                Some(ex)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(existing) = existing_compatible {
            if let Some(q) = clean_quote.as_deref() {
                record_mention(&src, Some(q));
                record_mention(&dst, Some(q));
            }
            if via_synonym {
                report.edges_synonym_corroborated += 1;
            }
            pending_corroborations.push((
                epistia::EdgeEvidenceInput {
                    edge_id: existing.id,
                    source_id: source_id.to_string(),
                    section: clean_section,
                    quote: clean_quote,
                    note: clean_note,
                },
                existing.has_human_review,
                clean_props,
            ));
            continue;
        }

        // Exact relation reuse keyed by `(rel_label, rel_body)` first.
        let rkey = (norm_key(rel_label), norm_key(resolved_body));
        let resolved_rel_id = if let Some(r) = rel_ids.get(&rkey) {
            Some(r.clone())
        } else if let Some(existing) = c
            .find_relation(rel_label, explicit_body)
            .await
            .map_err(|er| er.to_string())?
        {
            rel_ids.insert(rkey.clone(), existing.clone());
            report.relations_reused += 1;
            Some(existing)
        } else {
            if unmatched_rel_seen.insert(rkey.clone()) {
                unmatched_rel_keys.push((
                    rkey.clone(),
                    rel_label.to_string(),
                    resolved_body.to_string(),
                ));
            }
            None
        };

        // Attach edge-level provenance (`section`, `note`, `quote`) in `edge.evidence`.
        let mut ev = Map::new();
        ev.insert("section".into(), json!(unit.heading));
        if let Some(note) = clean_note.as_deref() {
            ev.insert("note".into(), json!(note));
        }
        if let Some(q) = clean_quote.as_deref() {
            ev.insert("quote".into(), json!(q));
            // Also anchor quote mentions on both endpoints so Kev P1 gets sharp evidence spans!
            record_mention(&src, Some(q));
            record_mention(&dst, Some(q));
        }
        let evidence_str = Some(Value::Object(ev).to_string());
        // Sanitize LLM-extracted validity dates: keep only valid ISO-8601 strings where
        // valid_from < valid_until; silently drop malformed date strings rather than dropping the edge.
        let mut valid_from = e
            .valid_from
            .as_deref()
            .and_then(|s| epistia::normalize_timestamp(s).ok())
            .or_else(|| default_valid_from.map(str::to_string));
        let mut valid_until = e
            .valid_until
            .as_deref()
            .and_then(|s| epistia::normalize_timestamp(s).ok());
        if let (Some(vf), Some(vu)) = (&valid_from, &valid_until) {
            if vf >= vu {
                valid_from = None;
                valid_until = None;
            }
        }
        staged_edges.push(StagedEdge {
            src,
            dst,
            resolved_body: resolved_body.to_string(),
            rkey,
            resolved_rel_id,
            evidence_str,
            section: clean_section,
            quote: clean_quote,
            note: clean_note,
            valid_from,
            valid_until,
            props: clean_props,
        });
    }

    // Phase 2: Same-label semantic relation reuse (Keuze 1) — prevents 40+ duplicate
    // `uses` / `evaluated_on` relation nodes caused by trivial `rel_body` rephrasings
    // while keeping genuine homonyms separate.
    if !unmatched_rel_keys.is_empty() {
        let rel_thresh = relation_reuse_threshold.filter(|&t| t > 0.0 && t <= 1.0);
        if let (Some(rthresh), Some(embedder)) = (rel_thresh, c.embedder()) {
            let texts: Vec<String> = unmatched_rel_keys
                .iter()
                .map(|(_, lbl, body)| epistia::embed::embed_text(lbl, body))
                .collect();
            let vecs = embedder.embed(&texts).await.map_err(|e| e.to_string())?;
            if vecs.len() != unmatched_rel_keys.len() {
                return Err(format!(
                    "embedder returned {} vectors for {} unmatched relations",
                    vecs.len(),
                    unmatched_rel_keys.len()
                ));
            }
            let mut accepted_rels_in_batch: Vec<(String, String, Vec<f32>)> = Vec::new();
            let ns = c.namespace();
            for ((rkey, rel_label, resolved_body), vec) in
                unmatched_rel_keys.into_iter().zip(vecs)
            {
                let norm_lbl = rkey.0.clone();
                let mut best: Option<(String, f32)> = c
                    .store()
                    .find_similar_relation_same_label(ns, &rel_label, &vec, rthresh)
                    .await
                    .map_err(|e| e.to_string())?;
                for (acc_id, acc_norm_lbl, acc_vec) in &accepted_rels_in_batch {
                    if acc_norm_lbl == &norm_lbl {
                        let sim = cosine_sim(&vec, acc_vec);
                        if sim >= rthresh && best.as_ref().is_none_or(|(_, b)| sim > *b) {
                            best = Some((acc_id.clone(), sim));
                        }
                    }
                }
                if let Some((canonical_rel_id, _)) = best {
                    rel_ids.insert(rkey, canonical_rel_id);
                    report.relations_reused += 1;
                    report.relations_semantically_reused += 1;
                } else {
                    let id = uuid::Uuid::now_v7().to_string();
                    pending_preembedded.push((
                        Node::new("relation", rel_label, resolved_body)
                            .id(&id)
                            .source_id(source_id),
                        Some(vec.clone()),
                    ));
                    accepted_rels_in_batch.push((id.clone(), norm_lbl, vec));
                    rel_ids.insert(rkey, id);
                    report.relations_created += 1;
                }
            }
        } else {
            for (rkey, rel_label, resolved_body) in unmatched_rel_keys {
                let id = uuid::Uuid::now_v7().to_string();
                pending_unembedded.push(
                    Node::new("relation", rel_label, resolved_body)
                        .id(&id)
                        .source_id(source_id),
                );
                rel_ids.insert(rkey, id);
                report.relations_created += 1;
            }
        }
    }

    for se in staged_edges {
        let rel_id = se
            .resolved_rel_id
            .or_else(|| rel_ids.get(&se.rkey).cloned())
            .expect("relation id resolved");
        let _ = se.resolved_body;
        pending_edges.push(PendingNewEdge {
            src: se.src,
            rel_id,
            dst: se.dst,
            evidence_str: se.evidence_str,
            section: se.section,
            quote: se.quote,
            note: se.note,
            valid_from: se.valid_from,
            valid_until: se.valid_until,
            props: se.props,
        });
    }

    // D32 + embed-first atomicity: single atomic transaction for all new content + relation nodes
    // without re-embedding nodes already embedded during semantic deduplication.
    if !pending_preembedded.is_empty() {
        if !pending_unembedded.is_empty() {
            if let Some(embedder) = c.embedder() {
                let texts: Vec<String> = pending_unembedded
                    .iter()
                    .map(|n| c.embed_node_text(&n.label, &n.body))
                    .collect();
                let vecs = embedder.embed(&texts).await.map_err(|e| e.to_string())?;
                if vecs.len() != pending_unembedded.len() {
                    return Err(format!(
                        "embedder returned {} vectors for {} pending nodes",
                        vecs.len(),
                        pending_unembedded.len()
                    ));
                }
                pending_preembedded.extend(
                    pending_unembedded
                        .into_iter()
                        .zip(vecs.into_iter().map(Some)),
                );
            } else {
                pending_preembedded
                    .extend(pending_unembedded.into_iter().map(|n| (n, None)));
            }
        }
        c.add_nodes_preembedded(pending_preembedded)
            .await
            .map_err(|e| e.to_string())?;
    } else if !pending_unembedded.is_empty() {
        c.add_nodes(pending_unembedded)
            .await
            .map_err(|e| e.to_string())?;
    }

    // Reversible cross-document entity aliases (recorded after nodes are persisted).
    for (alias_id, canonical_id, judge_p, decision_id) in pending_aliases {
        c.alias_node(
            &alias_id,
            &canonical_id,
            Some(source_id),
            judge_p,
            decision_id.as_deref(),
        )
        .await
        .map_err(|e| e.to_string())?;
    }

    // Core provenance mentions (quote-anchored where verbatim quote matched).
    for (node_id, start, end) in pending_mentions {
        c.add_mention(&node_id, source_id, start, end)
            .await
            .map_err(|e| e.to_string())?;
        report.mentions_recorded += 1;
    }

    // Proposed edges (with edge.evidence metadata, initial edge_evidence row, and optional bi-temporal validity).
    for pe in pending_edges {
        let mut edge = Edge::proposed(pe.src, &pe.rel_id, pe.dst).layer(&norm_layer);
        edge.evidence = pe.evidence_str;
        edge.valid_from = pe.valid_from;
        edge.valid_until = pe.valid_until;
        edge.props = pe.props;
        let eid = c.add_edge(edge).await.map_err(|e| e.to_string())?;
        c.store()
            .upsert_edge_evidence(
                c.namespace(),
                epistia::EdgeEvidenceInput {
                    edge_id: eid.clone(),
                    source_id: source_id.to_string(),
                    section: pe.section,
                    quote: pe.quote,
                    note: pe.note,
                },
            )
            .await
            .map_err(|e| e.to_string())?;
        report.proposed_edge_ids.push(eid);
        report.edges_proposed += 1;
    }

    // Multi-source corroboration on existing edges (same `(src, rel_label, dst)` with compatible scope).
    for (ev, has_human_review, extra_props) in pending_corroborations {
        let eid = ev.edge_id.clone();
        if let Some(patch) = extra_props {
            c.store()
                .update_edge(c.namespace(), &eid, &epistia::EdgeUpdate::merge_props(patch))
                .await
                .map_err(|e| e.to_string())?;
        }
        let needs_judging = c
            .store()
            .upsert_edge_evidence(c.namespace(), ev)
            .await
            .map_err(|e| e.to_string())?;
        if needs_judging {
            report.edges_corroborated += 1;
            if !has_human_review && !report.corroborated_edge_ids.contains(&eid) {
                report.corroborated_edge_ids.push(eid);
            }
        } else {
            report.edges_deduped += 1;
        }
    }

    Ok(touched_ids)
}

struct JoinAllOrdered<'a, T> {
    futs: Vec<Option<std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>>>>,
    results: Vec<Option<T>>,
}

impl<'a, T: Unpin> std::future::Future for JoinAllOrdered<'a, T> {
    type Output = Vec<T>;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let this = &mut *self;
        let mut all_done = true;
        for i in 0..this.futs.len() {
            if let Some(fut) = this.futs[i].as_mut() {
                match fut.as_mut().poll(cx) {
                    std::task::Poll::Ready(val) => {
                        this.futs[i] = None;
                        this.results[i] = Some(val);
                    }
                    std::task::Poll::Pending => {
                        all_done = false;
                    }
                }
            }
        }
        if all_done {
            let out = this
                .results
                .iter_mut()
                .map(|r| r.take().expect("completed future result"))
                .collect();
            std::task::Poll::Ready(out)
        } else {
            std::task::Poll::Pending
        }
    }
}

pub(crate) async fn join_all_ordered<'a, T: Unpin>(
    futs: Vec<std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>>>,
) -> Vec<T> {
    let n = futs.len();
    let results = (0..n).map(|_| None).collect();
    JoinAllOrdered {
        futs: futs.into_iter().map(Some).collect(),
        results,
    }
    .await
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestProgress {
    pub unit_index: usize,
    pub units_total: usize,
    pub heading: String,
    pub nodes_created: usize,
    pub nodes_reused: usize,
    pub edges_proposed: usize,
    pub error: Option<String>,
}

/// Graph-aware incremental ingestion of one Markdown document into an open `Epistia`.
///
/// Splits large documents into logical reading units (chapters/sections), pulls
/// relevant existing-graph context before EACH unit/wave via the 3-track selector,
/// extracts via `llm` (with anchor Unit 1 first + bounded parallel waves when
/// `opts.concurrency > 1`), and persists sequentially in document order so subsequent
/// waves/chapters see everything extracted so far.
pub async fn ingest_document(
    c: &Epistia,
    llm: &dyn Llm,
    uri: &str,
    title: &str,
    markdown: &str,
    opts: &IngestOpts,
) -> Result<IngestReport, String> {
    ingest_document_with_progress(c, llm, uri, title, markdown, opts, |_| {}).await
}

/// Same as [`ingest_document`], invoking `on_progress` after each reading unit completes.
pub async fn ingest_document_with_progress<F>(
    c: &Epistia,
    llm: &dyn Llm,
    uri: &str,
    title: &str,
    markdown: &str,
    opts: &IngestOpts,
    mut on_progress: F,
) -> Result<IngestReport, String>
where
    F: FnMut(IngestProgress) + Send,
{
    let t0 = Instant::now();
    let mut report = IngestReport {
        uri: uri.to_string(),
        ..Default::default()
    };

    // Idempotency check: skip unchanged documents already present in this namespace.
    if opts.skip_unchanged {
        if let Some(existing_sid) = c
            .find_source_in_namespace(markdown)
            .await
            .map_err(|e| e.to_string())?
        {
            report.source_id = existing_sid;
            report.skipped_unchanged = true;
            report.duration_ms = t0.elapsed().as_millis() as u64;
            return Ok(report);
        }
    }

    let units = split_units_for_opts(c, title, markdown, opts).await;
    report.units_total = units.len();
    if units.is_empty() {
        report.duration_ms = t0.elapsed().as_millis() as u64;
        return Ok(report);
    }

    let source_id = c
        .add_source(uri, Some("text/markdown"), markdown)
        .await
        .map_err(|e| e.to_string())?;
    report.source_id = source_id.clone();

    run_units_extraction(
        c,
        llm,
        &source_id,
        markdown,
        &units,
        opts,
        None,
        &mut report,
        &mut on_progress,
    )
    .await?;

    report.duration_ms = t0.elapsed().as_millis() as u64;
    Ok(report)
}

/// Incremental v1 -> v2 document update by `uri` (layer-aware & bi-temporal).
///
/// Looks up the latest previously ingested source for `(namespace, uri)`:
/// - If no prior version exists, falls back cleanly to full ingestion.
/// - If the document is unchanged, skips with 0 LLM calls (`skipped_unchanged = true`).
/// - Otherwise splits both old and new versions into reading units and diffs by heading:
///   - Unchanged sections are skipped (0 LLM calls) and their `edge_evidence` is migrated
///     forward from `old_source_id` to `new_source_id` within `opts.layer`.
///   - Modified or removed sections have their v1 `edge_evidence` invalidated within
///     `opts.layer`: multi-source edges recompute `judge_p`, while sole-source edges are
///     closed bi-temporally (`status = 'superseded'`, `valid_until = effective_at`).
///   - Only modified and newly added sections are sent to the LLM, stamping newly extracted
///     edges with `valid_from = effective_at` (when the LLM does not specify one).
pub async fn update_document(
    c: &Epistia,
    llm: &dyn Llm,
    uri: &str,
    title: &str,
    markdown: &str,
    opts: &IngestOpts,
) -> Result<IngestReport, String> {
    update_document_with_progress(c, llm, uri, title, markdown, opts, |_| {}).await
}

/// Same as [`update_document`], invoking `on_progress` after each changed reading unit.
pub async fn update_document_with_progress<F>(
    c: &Epistia,
    llm: &dyn Llm,
    uri: &str,
    title: &str,
    markdown: &str,
    opts: &IngestOpts,
    mut on_progress: F,
) -> Result<IngestReport, String>
where
    F: FnMut(IngestProgress) + Send,
{
    let t0 = Instant::now();
    let norm_layer = epistia::normalize_layer_name(&opts.layer).map_err(|e| e.to_string())?;
    let mut report = IngestReport {
        uri: uri.to_string(),
        ..Default::default()
    };

    let existing = c
        .store()
        .find_latest_source_by_uri(c.namespace(), uri)
        .await
        .map_err(|e| e.to_string())?;

    let effective_at = match opts
        .reference_date
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => epistia::temporal::normalize_timestamp(raw).map_err(|e| e.to_string())?,
        None => epistia::temporal::now_utc_iso(),
    };

    // No previous version under this URI: ingest normally (stamping valid_from if reference_date set).
    let Some((old_source_id, _old_sha, old_payload)) = existing else {
        let units = split_units_for_opts(c, title, markdown, opts).await;
        report.units_total = units.len();
        if units.is_empty() {
            report.duration_ms = t0.elapsed().as_millis() as u64;
            return Ok(report);
        }
        let source_id = c
            .add_source(uri, Some("text/markdown"), markdown)
            .await
            .map_err(|e| e.to_string())?;
        report.source_id = source_id.clone();
        let default_vf = opts
            .reference_date
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|_| effective_at.as_str());
        run_units_extraction(
            c,
            llm,
            &source_id,
            markdown,
            &units,
            opts,
            default_vf,
            &mut report,
            &mut on_progress,
        )
        .await?;
        report.duration_ms = t0.elapsed().as_millis() as u64;
        return Ok(report);
    };

    report.updated_from_source_id = Some(old_source_id.clone());

    if old_payload.trim() == markdown.trim() {
        report.source_id = old_source_id;
        report.skipped_unchanged = true;
        report.duration_ms = t0.elapsed().as_millis() as u64;
        return Ok(report);
    }

    let old_units = split_units_for_opts(c, title, &old_payload, opts).await;
    let new_units = split_units_for_opts(c, title, markdown, opts).await;
    report.units_total = new_units.len();

    let mut old_by_heading: HashMap<String, Vec<String>> = HashMap::new();
    for u in &old_units {
        old_by_heading
            .entry(u.heading.clone())
            .or_default()
            .push(u.text.trim().to_string());
    }
    let mut new_by_heading: HashMap<String, Vec<String>> = HashMap::new();
    for u in &new_units {
        new_by_heading
            .entry(u.heading.clone())
            .or_default()
            .push(u.text.trim().to_string());
    }

    let mut unchanged_headings: HashSet<String> = HashSet::new();
    let mut invalidated_sections: Vec<String> = Vec::new();
    for (h, old_texts) in &old_by_heading {
        if new_by_heading.get(h) == Some(old_texts) {
            unchanged_headings.insert(h.clone());
        } else {
            invalidated_sections.push(h.clone());
        }
    }
    invalidated_sections.sort();

    let changed_units: Vec<ReadingUnit> = new_units
        .iter()
        .filter(|u| !unchanged_headings.contains(&u.heading))
        .cloned()
        .collect();
    report.units_skipped_unchanged = new_units.len().saturating_sub(changed_units.len());

    if invalidated_sections.is_empty() && changed_units.is_empty() {
        report.source_id = old_source_id;
        report.skipped_unchanged = true;
        report.duration_ms = t0.elapsed().as_millis() as u64;
        return Ok(report);
    }

    let new_source_id = c
        .add_source(uri, Some("text/markdown"), markdown)
        .await
        .map_err(|e| e.to_string())?;
    report.source_id = new_source_id.clone();

    // 1. Carry unchanged section evidence forward from old_source_id -> new_source_id.
    let mut unchanged_vec: Vec<String> = unchanged_headings.into_iter().collect();
    unchanged_vec.sort();
    if !unchanged_vec.is_empty() {
        c.store()
            .migrate_unchanged_source_evidence(
                c.namespace(),
                &old_source_id,
                &new_source_id,
                &norm_layer,
                &unchanged_vec,
            )
            .await
            .map_err(|e| e.to_string())?;
    }

    // 2. Invalidate removed/modified sections' v1 evidence (bi-temporal close or judge_p recompute).
    if !invalidated_sections.is_empty() {
        let (ev_removed, edges_sup, edges_recomp) = c
            .store()
            .invalidate_source_evidence(
                c.namespace(),
                &old_source_id,
                &norm_layer,
                Some(&invalidated_sections),
                &effective_at,
                &new_source_id,
                c.corroboration_alpha(),
                c.default_margin(),
            )
            .await
            .map_err(|e| e.to_string())?;
        report.evidence_invalidated = ev_removed;
        report.edges_superseded = edges_sup;
        report.edges_recomputed = edges_recomp;
    }

    // 3. Extract only changed/added sections with valid_from = effective_at.
    if !changed_units.is_empty() {
        run_units_extraction(
            c,
            llm,
            &new_source_id,
            markdown,
            &changed_units,
            opts,
            Some(&effective_at),
            &mut report,
            &mut on_progress,
        )
        .await?;
    }

    report.duration_ms = t0.elapsed().as_millis() as u64;
    Ok(report)
}

async fn split_units_for_opts(
    c: &Epistia,
    title: &str,
    markdown: &str,
    opts: &IngestOpts,
) -> Vec<ReadingUnit> {
    let mut units = if opts.semantic_chunking {
        split_reading_units_semantic(
            title,
            markdown,
            opts.max_unit_chars,
            c.embedder().map(|e| e.as_ref()),
        )
        .await
    } else {
        split_reading_units(title, markdown, opts.max_unit_chars)
    };
    if let Some(explicit) = opts.language.as_deref().and_then(normalize_language_label) {
        for u in &mut units {
            u.source_language = Some(explicit.clone());
        }
    }
    units
}

#[allow(clippy::too_many_arguments)]
async fn run_units_extraction<F>(
    c: &Epistia,
    llm: &dyn Llm,
    source_id: &str,
    markdown: &str,
    units: &[ReadingUnit],
    opts: &IngestOpts,
    default_valid_from: Option<&str>,
    report: &mut IngestReport,
    on_progress: &mut F,
) -> Result<(), String>
where
    F: FnMut(IngestProgress) + Send,
{
    if units.is_empty() {
        return Ok(());
    }
    on_progress(IngestProgress {
        unit_index: 0,
        units_total: units.len(),
        heading: units[0].heading.clone(),
        nodes_created: report.nodes_created,
        nodes_reused: report.nodes_reused,
        edges_proposed: report.edges_proposed,
        error: None,
    });

    let conc = opts.concurrency.max(1);
    let mut recent_node_ids: Vec<String> = Vec::new();
    let mut seen_touched: HashSet<String> = HashSet::new();
    let mut doc_entity_ids: HashMap<(String, String), String> = HashMap::new();
    let mut cross_doc_cache: CrossDocMergeCache = HashMap::new();

    // Anchor Unit 0 runs alone first so Abstract/Intro establishes core entities before
    // remaining units execute in bounded parallel waves of `conc`.
    let mut waves: Vec<std::ops::Range<usize>> = Vec::new();
    waves.push(0..1);
    let mut cursor = 1usize;
    while cursor < units.len() {
        let end = (cursor + conc).min(units.len());
        waves.push(cursor..end);
        cursor = end;
    }

    for wave in waves {
        let mut prepared: Vec<(usize, &ReadingUnit, GraphContext)> = Vec::with_capacity(wave.len());
        for idx in wave {
            let unit = &units[idx];
            let mut ctx = select_context(c, unit, &recent_node_ids, &opts.context).await?;
            ctx.reference_date = opts.reference_date.clone();
            prepared.push((idx, unit, ctx));
        }

        let wave_results: Vec<Result<Extraction, String>> = if prepared.len() == 1 {
            let (_, unit, ctx) = &prepared[0];
            vec![
                extract_unit_with_passes(
                    llm,
                    unit,
                    ctx,
                    opts.context.max_prompt_chars,
                    opts.passes,
                )
                .await,
            ]
        } else {
            let futs = prepared
                .iter()
                .map(|(_, unit, ctx)| {
                    Box::pin(extract_unit_with_passes(
                        llm,
                        unit,
                        ctx,
                        opts.context.max_prompt_chars,
                        opts.passes,
                    ))
                        as std::pin::Pin<
                            Box<dyn std::future::Future<Output = Result<Extraction, String>> + Send + '_>,
                        >
                })
                .collect();
            join_all_ordered(futs).await
        };

        let mut wave_touched: Vec<String> = Vec::new();
        for ((idx, unit, ctx), res) in prepared.iter().zip(wave_results) {
            let before_nodes = report.nodes_created;
            let before_merged = report.nodes_semantically_merged;
            let before_edges = report.edges_proposed;
            match res {
                Ok(ex) => {
                    let touched = persist_unit_extraction_full(
                        c,
                        source_id,
                        markdown,
                        unit,
                        &ex,
                        report,
                        opts.semantic_dedup_threshold,
                        opts.relation_reuse_threshold,
                        &opts.layer,
                        default_valid_from,
                        opts.judge_cross_doc_dedup,
                        opts.allow_self_loops,
                        &mut doc_entity_ids,
                        &mut cross_doc_cache,
                    )
                    .await?;
                    report.units_succeeded += 1;
                    if !touched.is_empty() {
                        for tid in &touched {
                            if seen_touched.insert(tid.clone()) {
                                report.touched_node_ids.push(tid.clone());
                            }
                        }
                        wave_touched.extend(touched);
                    }
                    if opts.verbose {
                        let merged_delta = report.nodes_semantically_merged - before_merged;
                        if merged_delta > 0 {
                            eprintln!(
                                "epistia-ingest [{}/{}] \"{}\" (ctx={} nodes, {} edges) -> +{} nodes ({} sem-merged), +{} edges",
                                idx + 1,
                                units.len(),
                                unit.heading,
                                ctx.nodes.len(),
                                ctx.edges.len(),
                                report.nodes_created - before_nodes,
                                merged_delta,
                                report.edges_proposed - before_edges,
                            );
                        } else {
                            eprintln!(
                                "epistia-ingest [{}/{}] \"{}\" (ctx={} nodes, {} edges) -> +{} nodes, +{} edges",
                                idx + 1,
                                units.len(),
                                unit.heading,
                                ctx.nodes.len(),
                                ctx.edges.len(),
                                report.nodes_created - before_nodes,
                                report.edges_proposed - before_edges,
                            );
                        }
                    }
                    on_progress(IngestProgress {
                        unit_index: idx + 1,
                        units_total: units.len(),
                        heading: unit.heading.clone(),
                        nodes_created: report.nodes_created,
                        nodes_reused: report.nodes_reused,
                        edges_proposed: report.edges_proposed,
                        error: None,
                    });
                }
                Err(err) => {
                    report.units_failed += 1;
                    let msg = format!("unit {}/{} ({}): {err}", idx + 1, units.len(), unit.heading);
                    if opts.verbose {
                        eprintln!("epistia-ingest WARN: {msg}");
                    }
                    report.errors.push(msg.clone());
                    on_progress(IngestProgress {
                        unit_index: idx + 1,
                        units_total: units.len(),
                        heading: unit.heading.clone(),
                        nodes_created: report.nodes_created,
                        nodes_reused: report.nodes_reused,
                        edges_proposed: report.edges_proposed,
                        error: Some(msg),
                    });
                }
            }
        }
        if !wave_touched.is_empty() {
            if wave_touched.len() > 24 {
                recent_node_ids = wave_touched[wave_touched.len() - 24..].to_vec();
            } else {
                recent_node_ids = wave_touched;
            }
        }
    }
    Ok(())
}

/// Convenience helper: open `core_db` cleanly via D46 `Epistia::builder()`,
/// build an `OpenAiCompatLlm`, and ingest one Markdown document incrementally.
pub async fn ingest_markdown_with_uri(
    core_db: &Path,
    uri: &str,
    title: &str,
    markdown: &str,
    llm_cfg: &LlmConfig,
    namespace: &str,
    opts: &IngestOpts,
) -> Result<IngestReport, String> {
    let c = Epistia::builder()
        .sqlite(core_db)
        .namespace(namespace)
        .build()
        .await
        .map_err(|e| e.to_string())?;
    let llm = OpenAiCompatLlm::new(llm_cfg.clone())?;
    ingest_document(&c, &llm, uri, title, markdown, opts).await
}

/// Collect all `.md` files under `dir` recursively in deterministic sorted order.
pub fn collect_markdown_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    collect_md_rec(dir, &mut files)?;
    files.sort();
    Ok(files)
}

fn collect_md_rec(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if path.is_dir() {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !name.starts_with('.') {
                collect_md_rec(&path, out)?;
            }
        } else if path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("md"))
        {
            out.push(path);
        }
    }
    Ok(())
}

/// Incrementally ingest every `.md` file in `dir` against the growing graph.
/// Unchanged files (by `source.sha256`) are skipped automatically unless `skip_unchanged = false`.
pub async fn ingest_directory(
    c: &Epistia,
    llm: &dyn Llm,
    dir: &Path,
    opts: &IngestOpts,
) -> Result<Vec<IngestReport>, String> {
    let files = collect_markdown_files(dir)?;
    let mut reports = Vec::with_capacity(files.len());
    for file in files {
        let markdown =
            std::fs::read_to_string(&file).map_err(|e| format!("read {}: {e}", file.display()))?;
        let title = file
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "doc".into());
        let uri = file
            .canonicalize()
            .map(|p| format!("file://{}", p.display()))
            .unwrap_or_else(|_| file.display().to_string());
        let rep = ingest_document(c, llm, &uri, &title, &markdown, opts).await?;
        reports.push(rep);
    }
    Ok(reports)
}

/// Run core P1 entailment (respecting `c.default_margin()`!) over pending
/// proposed edges (or a specific selection) and optionally run P4 contradiction
/// checks against existing confirmed edges on the same endpoint pairs.
pub async fn verify_pending(
    c: &Epistia,
    edge_ids: Option<&[String]>,
    check_contradictions: bool,
) -> Result<VerifyReport, String> {
    verify_pending_with_concurrency(c, edge_ids, check_contradictions, 1).await
}

/// Same as `verify_pending`, with configurable bounded concurrency for P1 entailment
/// groups and P4 contradiction pairs (`1` = sequential, safe for local single-GPU).
pub async fn verify_pending_with_concurrency(
    c: &Epistia,
    edge_ids: Option<&[String]>,
    check_contradictions: bool,
    concurrency: usize,
) -> Result<VerifyReport, String> {
    let t0 = Instant::now();
    let judge = c
        .judge_provider()
        .ok_or("no judge configured (cannot run entailment without Kev)")?;
    let ns = c.namespace();
    let margin = c.default_margin();
    let conc = concurrency.max(1);
    let opts = ReasonOpts {
        margin,
        concurrency: conc,
        ..Default::default()
    };

    let target_ids: Vec<String> = match edge_ids {
        Some(ids) => ids.to_vec(),
        None => c
            .store()
            .proposed_edges(ns)
            .await
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(|e| e.id)
            .collect(),
    };
    if target_ids.is_empty() {
        return Ok(VerifyReport {
            margin_used: margin,
            duration_ms: t0.elapsed().as_millis() as u64,
            ..Default::default()
        });
    }

    let ents = epistia::reason::entail_selection_with_alpha(
        c.store(),
        judge.as_ref(),
        ns,
        &target_ids,
        &opts,
        c.corroboration_alpha(),
    )
    .await
    .map_err(|e| e.to_string())?;

    let gate_str = |g: Gate| -> String {
        match g {
            Gate::Accepted => "accepted".to_string(),
            Gate::BelowMargin => "below_margin".to_string(),
        }
    };

    let mut rep = VerifyReport {
        edges_checked: ents.len(),
        confirmed: ents.iter().filter(|r| r.status == EdgeStatus::Confirmed).count(),
        rejected: ents.iter().filter(|r| r.status == EdgeStatus::Rejected).count(),
        proposed_flagged: ents
            .iter()
            .filter(|r| matches!(r.status, EdgeStatus::Tentative | EdgeStatus::Proposed))
            .count(),
        margin_used: margin,
        entailments: ents
            .iter()
            .map(|r| RememberEntailmentRecord {
                edge_id: r.edge_id.clone(),
                status: r.status.as_str().to_string(),
                probability: r.answer.probability,
                margin: r.answer.margin,
                gate: gate_str(r.answer.gate),
            })
            .collect(),
        ..Default::default()
    };

    // P4 contradiction check: check every newly confirmed edge against existing
    // confirmed edges on both the same endpoint pair (`same_pair`) AND same
    // `(src, synonymous rel)` targeting a different `dst` (`same_src_rel`).
    if check_contradictions {
        const MAX_SAME_SRC_REL: usize = 5;
        let mut seen_pairs: HashSet<(String, String)> = HashSet::new();
        let mut candidate_pairs: Vec<(String, String, &'static str)> = Vec::new();
        for ent in ents.iter().filter(|r| r.status == EdgeStatus::Confirmed) {
            if let Ok(Some(edge)) = c.store().get_edge(ns, &ent.edge_id).await {
                for (a, b) in [
                    (edge.src.as_str(), edge.dst.as_str()),
                    (edge.dst.as_str(), edge.src.as_str()),
                ] {
                    if let Ok(existing) = c.store().edges_between(ns, a, b).await {
                        for ex in existing {
                            if ex.status == "confirmed"
                                && ex.id != ent.edge_id
                                && epistia::intervals_overlap(
                                    edge.valid_from.as_deref(),
                                    edge.valid_until.as_deref(),
                                    ex.valid_from.as_deref(),
                                    ex.valid_until.as_deref(),
                                )
                            {
                                let key = if ent.edge_id < ex.id {
                                    (ent.edge_id.clone(), ex.id.clone())
                                } else {
                                    (ex.id.clone(), ent.edge_id.clone())
                                };
                                if seen_pairs.insert(key) {
                                    candidate_pairs.push((ent.edge_id.clone(), ex.id, "same_pair"));
                                }
                            }
                        }
                    }
                }

                // Scope 2: same `(src, synonymous rel)` -> different `dst`
                let rel_label = c
                    .store()
                    .get_node(ns, &edge.rel_id)
                    .await
                    .ok()
                    .flatten()
                    .map(|n| n.label)
                    .unwrap_or_default();
                if !rel_label.is_empty() {
                    let new_norm = norm_key(&rel_label);
                    let new_stem = canonical_active_rel_stem(&rel_label);
                    if let Ok(node_edges) = c.store().resolved_edges_for_node(ns, &edge.src).await {
                        let mut added = 0usize;
                        for ex in node_edges {
                            if added >= MAX_SAME_SRC_REL {
                                break;
                            }
                            if ex.src == edge.src
                                && ex.dst != edge.dst
                                && ex.status == "confirmed"
                                && ex.id != ent.edge_id
                                && (norm_key(&ex.rel_label) == new_norm
                                    || canonical_active_rel_stem(&ex.rel_label) == new_stem)
                                && epistia::intervals_overlap(
                                    edge.valid_from.as_deref(),
                                    edge.valid_until.as_deref(),
                                    ex.valid_from.as_deref(),
                                    ex.valid_until.as_deref(),
                                )
                            {
                                let key = if ent.edge_id < ex.id {
                                    (ent.edge_id.clone(), ex.id.clone())
                                } else {
                                    (ex.id.clone(), ent.edge_id.clone())
                                };
                                if seen_pairs.insert(key) {
                                    candidate_pairs.push((
                                        ent.edge_id.clone(),
                                        ex.id,
                                        "same_src_rel",
                                    ));
                                    added += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        if conc <= 1 && candidate_pairs.len() > 1 {
            let raw_pairs: Vec<(String, String)> = candidate_pairs
                .iter()
                .map(|(a, b, _)| (a.clone(), b.clone()))
                .collect();
            rep.contradictions_checked += raw_pairs.len();
            if let Ok(batch_res) = c.contradict_batch(&raw_pairs, opts.clone()).await {
                for ((new_eid, old_eid, ans, row_id), (_, _, scope)) in
                    batch_res.into_iter().zip(candidate_pairs.iter())
                {
                    let is_conflict = row_id.is_some();
                    let acc_true =
                        matches!(ans.value, AnswerValue::Bool(true)) && ans.gate == Gate::Accepted;
                    if is_conflict || acc_true {
                        rep.contradictions_recorded += 1;
                    }
                    if is_conflict || ans.gate == Gate::BelowMargin {
                        rep.contradictions.push(RememberContradictionRecord {
                            new_edge_id: new_eid,
                            existing_edge_id: old_eid,
                            contradiction_id: row_id,
                            contradicts: matches!(ans.value, AnswerValue::Bool(true)),
                            probability: ans.probability,
                            margin: ans.margin,
                            gate: gate_str(ans.gate),
                            scope: (*scope).to_string(),
                        });
                    }
                }
            }
        } else {
            for wave in candidate_pairs.chunks(conc) {
                rep.contradictions_checked += wave.len();
                let results = if wave.len() == 1 {
                    let (ea, eb, _) = &wave[0];
                    vec![c.contradict(ea, eb, opts.clone()).await]
                } else {
                    let futs = wave
                        .iter()
                        .map(|(ea, eb, _)| {
                            let o = opts.clone();
                            Box::pin(async move { c.contradict(ea, eb, o).await })
                                as std::pin::Pin<
                                    Box<
                                        dyn std::future::Future<
                                                Output = epistia::Result<(
                                                    epistia::Answer,
                                                    Option<String>,
                                                )>,
                                            > + Send
                                            + '_,
                                    >,
                                >
                        })
                        .collect();
                    join_all_ordered(futs).await
                };
                for (res, (new_eid, old_eid, scope)) in results.into_iter().zip(wave.iter()) {
                    if let Ok((ans, row_id)) = res {
                        let is_conflict = row_id.is_some();
                        if is_conflict
                            || (matches!(ans.value, AnswerValue::Bool(true))
                                && ans.gate == Gate::Accepted)
                        {
                            rep.contradictions_recorded += 1;
                        }
                        if is_conflict || ans.gate == Gate::BelowMargin {
                            rep.contradictions.push(RememberContradictionRecord {
                                new_edge_id: new_eid.clone(),
                                existing_edge_id: old_eid.clone(),
                                contradiction_id: row_id,
                                contradicts: matches!(ans.value, AnswerValue::Bool(true)),
                                probability: ans.probability,
                                margin: ans.margin,
                                gate: gate_str(ans.gate),
                                scope: (*scope).to_string(),
                            });
                        }
                    }
                }
            }
        }
    }

    rep.duration_ms = t0.elapsed().as_millis() as u64;
    Ok(rep)
}
