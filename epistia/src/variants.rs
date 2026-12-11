//! Explicit `variant_of` / `alias_of` Entity Variant Linker (TODO #4).
//!
//! Connects versioned, qualified, or alternate-named `topic` entities (e.g.
//! `gpt-4o-mini-2024-07-18 --[variant_of]--> GPT-4o-mini`,
//! `Llama-3.1-70B-Instruct --[variant_of]--> Llama-3.1`,
//! `Mem0g --[variant_of]--> Mem0`,
//! `A-Mem (Xu et al., 2025) --[alias_of]--> A-Mem`)
//! **without** merging them — preserving exact scores/properties on each node
//! while allowing `expand`, PPR, and `epistia-ask` to bridge across variants.
//!
//! Design:
//! 1. **No LLM knowledge injection (1A):** Only links existing `topic`-role nodes
//!    present in the graph (`specific --[variant_of|alias_of]--> base`); never
//!    synthesizes virtual base nodes or links sibling variants directly.
//! 2. **Judge-gated C1-batched verification (2B):** Deterministic lexical +
//!    cosine prefilter generates candidate pairs, reduces transitive shortcuts
//!    (preferring direct parents like `Llama-3.1-70B-Instruct -> Llama-3.1` over
//!    skipping to `Llama`), and evaluates each candidate in C1-batched 3-way
//!    `choice` calls (`variant_of` / `alias_of` / `neither`) using ONLY the two
//!    node descriptions in `state`. Confirmed only when `p >= threshold` and
//!    `gate == Accepted`.
//! 3. **Dual entrypoints (3):** Runs incrementally on newly touched nodes during
//!    `epistia-ingest` AND full-namespace as a maintenance pass in `epistia-manage`.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::error::Result;
use crate::judge::{AnswerValue, Gate, Questions, ReasonOpts};
use crate::model::{Edge, EdgeStatus};
use crate::reason::ask_logged;
use crate::Epistia;

/// Default judge probability threshold for confirming `variant_of` / `alias_of` links.
pub const DEFAULT_VARIANT_THRESHOLD: f32 = 0.85;
/// Default minimum embedding cosine similarity for structural specialization candidates
/// (applied when both nodes have stored embeddings in `node_vec`).
pub const DEFAULT_VARIANT_COSINE: f32 = 0.65;
/// Minimum embedding cosine similarity for purely semantic (non-lexical) `alias_of` candidates.
pub const DEFAULT_ALIAS_COSINE: f32 = 0.88;

const VARIANT_OF_BODY: &str =
    "Subject is a specific version, snapshot, size, configuration, ablation, or extension (variant) of the object entity.";
const ALIAS_OF_BODY: &str =
    "Subject and object are alternate names, abbreviations, or cited labels referring to the exact same entity or system.";

#[derive(Debug, Clone)]
pub struct VariantLinkOpts {
    /// Judge probability threshold (default `0.85`).
    pub threshold: f32,
    /// Minimum embedding cosine for lexical/structural variant candidates (default `0.65`).
    pub cosine_threshold: f32,
    /// Minimum embedding cosine for non-lexical pure-alias candidates (default `0.88`).
    /// Set `>= 1.0` to disable non-lexical alias candidates.
    pub alias_cosine_threshold: f32,
    /// Optional focus node IDs (e.g. newly ingested nodes): only evaluate pairs where
    /// at least one endpoint is in `focus_node_ids`. `None` scans the full namespace.
    pub focus_node_ids: Option<Vec<String>>,
    /// Maximum candidate pairs to send to the judge in one run (default `120`).
    pub max_candidates: usize,
    /// When `true`, run prefilter + judge classification without writing edges to SQLite.
    pub dry_run: bool,
}

impl Default for VariantLinkOpts {
    fn default() -> Self {
        Self {
            threshold: DEFAULT_VARIANT_THRESHOLD,
            cosine_threshold: DEFAULT_VARIANT_COSINE,
            alias_cosine_threshold: DEFAULT_ALIAS_COSINE,
            focus_node_ids: None,
            max_candidates: 120,
            dry_run: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VariantLinkRecord {
    pub specific_id: String,
    pub specific_label: String,
    pub base_id: String,
    pub base_label: String,
    /// `"variant_of"`, `"alias_of"`, or `"neither"`.
    pub verdict: String,
    pub probability: f32,
    pub margin: f32,
    pub cosine: Option<f32>,
    pub prefilter_reason: String,
    pub edge_id: Option<String>,
    pub decision_id: String,
    pub created: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VariantLinkReport {
    pub nodes_scanned: usize,
    pub candidates_found: usize,
    pub candidates_judged: usize,
    pub variant_links_created: usize,
    pub alias_links_created: usize,
    pub rejected_by_judge: usize,
    pub skipped_no_judge: bool,
    pub dry_run: bool,
    pub duration_ms: u64,
    pub decision_ids: Vec<String>,
    pub links: Vec<VariantLinkRecord>,
}

#[derive(Debug, Clone)]
struct TopicItem {
    id: String,
    label: String,
    body: String,
    vec: Option<Vec<f32>>,
    tokens: Vec<String>,
    token_set: HashSet<String>,
    lower: String,
}

#[derive(Debug, Clone)]
struct CandidatePair {
    spec_idx: usize,
    base_idx: usize,
    cosine: Option<f32>,
    reason: &'static str,
    /// True for structural specialization (`token_specialization` / `prefix_extension`),
    /// used for direct-parent transitive reduction.
    structural: bool,
}

fn tokenize_alnum(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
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

fn is_generic_single_base(w: &str) -> bool {
    matches!(
        w,
        "graph"
            | "model"
            | "models"
            | "system"
            | "systems"
            | "method"
            | "methods"
            | "data"
            | "memory"
            | "search"
            | "index"
            | "query"
            | "queries"
            | "text"
            | "chunk"
            | "chunks"
            | "node"
            | "nodes"
            | "edge"
            | "edges"
            | "entity"
            | "entities"
            | "score"
            | "scores"
            | "metric"
            | "metrics"
            | "agent"
            | "agents"
            | "prompt"
            | "prompts"
            | "context"
            | "retrieval"
            | "generation"
            | "framework"
            | "benchmark"
            | "dataset"
            | "algorithm"
            | "architecture"
            | "evaluation"
            | "extraction"
            | "embedding"
            | "embeddings"
            | "clustering"
            | "summary"
            | "summaries"
            | "community"
            | "communities"
            | "knowledge"
            | "document"
            | "documents"
            | "vector"
            | "hybrid"
            | "local"
            | "global"
            | "base"
            | "full"
            | "naive"
            | "paper"
            | "table"
            | "figure"
            | "appendix"
            | "section"
            | "future"
            | "work"
            | "study"
            | "result"
            | "results"
            | "experiment"
            | "baseline"
            | "approach"
            | "pipeline"
            | "stage"
            | "phase"
            | "layer"
            | "level"
            | "task"
            | "test"
            | "set"
            | "list"
            | "group"
            | "type"
            | "class"
            | "value"
            | "rate"
            | "cost"
            | "time"
            | "size"
            | "name"
            | "api"
            | "llm"
            | "llms"
            | "rag"
            | "kg"
            | "diversity"
            | "comprehensiveness"
            | "empowerment"
            | "directness"
            | "latency"
            | "accuracy"
            | "recall"
            | "precision"
    )
}

fn has_non_variant_prefix(lower: &str) -> bool {
    lower.starts_with("future work")
        || lower.starts_with("figure ")
        || lower.starts_with("table ")
        || lower.starts_with("appendix ")
        || lower.starts_with("section ")
}

/// Pure structural specialization check: returns `Some(reason)` if `spec` is strictly
/// more specific than `base` via token containment or compact prefix extension
/// (e.g. `GPT-3.5-turbo-1106 -> GPT-3.5`, `Mem0g -> Mem0`, `GPT-4o -> GPT-4`,
/// `A-Mem (Xu et al., 2025) -> A-Mem`, `LightRAG -Low Variant -> LightRAG`).
pub(crate) fn structural_specialization(
    spec_tokens: &[String],
    spec_set: &HashSet<String>,
    spec_lower: &str,
    base_tokens: &[String],
    base_set: &HashSet<String>,
    base_lower: &str,
) -> Option<&'static str> {
    if spec_tokens.is_empty() || base_tokens.is_empty() || spec_lower == base_lower {
        return None;
    }
    if has_non_variant_prefix(spec_lower) || has_non_variant_prefix(base_lower) {
        return None;
    }
    // Never treat a huge sentence-like label as a variant of a short entity name.
    if spec_tokens.len() > base_tokens.len() + 6 || spec_tokens.len() > 10 {
        return None;
    }
    // Guard against matching generic single-word bases like "model", "graph", "memory".
    if base_tokens.len() == 1 {
        let bt = &base_tokens[0];
        if bt.len() < 3 || is_generic_single_base(bt) {
            return None;
        }
    }

    // 1) Token-superset specialization: every token of `base` appears in `spec` and
    //    `spec` has strictly more tokens (e.g. `gpt-4o-mini-2024-07-18 -> GPT-4o-mini`,
    //    `Llama-3.1-70B-Instruct -> Llama-3.1`, `LangMem (Hot Path) -> LangMem`).
    if spec_tokens.len() > base_tokens.len() && base_set.is_subset(spec_set) {
        // Require either prefix alignment (base_tokens[0] == spec_tokens[0]) OR
        // contiguous subsequence match of base_tokens inside spec_tokens.
        let starts_same = spec_tokens[0] == base_tokens[0];
        let contiguous = spec_tokens
            .windows(base_tokens.len())
            .any(|w| w == base_tokens);
        if starts_same || contiguous {
            return Some("token_specialization");
        }
    }

    // 2) Compact prefix extension: handles attached suffixes without separators such as
    //    `Mem0g -> Mem0`, `GPT-4o -> GPT-4`, `gpt-4o-2024-11-20 -> GPT-4`,
    //    `GraphRAG2 -> GraphRAG`.
    if spec_tokens.len() >= base_tokens.len() {
        let k = base_tokens.len();
        let leading_match = base_tokens[..k - 1]
            .iter()
            .zip(spec_tokens[..k - 1].iter())
            .all(|(a, b)| a == b);
        if leading_match {
            let b_last = &base_tokens[k - 1];
            let s_last = &spec_tokens[k - 1];
            if s_last.len() > b_last.len() && s_last.starts_with(b_last.as_str()) {
                let suffix = &s_last[b_last.len()..];
                // Keep suffix tight (<= 4 chars, e.g. `g`, `o`, `v2`, `xl`, `pro`) and
                // require enough prefix specificity so `a` doesn't match `apple`.
                let base_specific_enough = k >= 2 || b_last.len() >= 3;
                // Avoid trivial English plural (`s` / `es`) on pure-alpha words without digits
                // (those belong to dedup, not variant_of).
                let is_trivial_plural = (suffix == "s" || suffix == "es")
                    && !b_last.chars().any(|c| c.is_ascii_digit())
                    && spec_tokens.len() == base_tokens.len();
                if base_specific_enough && suffix.len() <= 4 && !is_trivial_plural {
                    return Some("prefix_extension");
                }
            }
        }
    }

    None
}

fn truncate_body(s: &str, max_chars: usize) -> String {
    let clean = s.trim();
    if clean.chars().count() <= max_chars {
        return clean.to_string();
    }
    let mut out: String = clean.chars().take(max_chars).collect();
    out.push('…');
    out
}

/// Discover and judge-verify `variant_of` / `alias_of` links between existing `topic` nodes.
///
/// Degraded-safe: when no judge is configured, returns immediately with `skipped_no_judge = true`
/// and writes 0 edges.
pub async fn link_entity_variants(
    c: &Epistia,
    opts: &VariantLinkOpts,
) -> Result<VariantLinkReport> {
    let t0 = Instant::now();
    let mut report = VariantLinkReport {
        dry_run: opts.dry_run,
        ..Default::default()
    };

    let Some(judge) = c.judge_provider() else {
        report.skipped_no_judge = true;
        report.duration_ms = t0.elapsed().as_millis() as u64;
        return Ok(report);
    };

    let ns = c.namespace();
    let threshold = opts.threshold.clamp(0.5, 0.99);
    let raw_nodes = c.store().topic_nodes_with_optional_vectors(ns).await?;
    report.nodes_scanned = raw_nodes.len();
    if raw_nodes.len() < 2 {
        report.duration_ms = t0.elapsed().as_millis() as u64;
        return Ok(report);
    }

    let existing_pairs = c.store().existing_variant_alias_pairs(ns).await?;
    let focus_set: Option<HashSet<&str>> = opts
        .focus_node_ids
        .as_ref()
        .map(|ids| ids.iter().map(|s| s.as_str()).collect());

    let items: Vec<TopicItem> = raw_nodes
        .into_iter()
        .map(|(id, label, body, vec)| {
            let tokens = tokenize_alnum(&label);
            let token_set: HashSet<String> = tokens.iter().cloned().collect();
            let lower = label.trim().to_lowercase();
            TopicItem {
                id,
                label,
                body,
                vec,
                tokens,
                token_set,
                lower,
            }
        })
        .collect();

    // Step 1: Collect all structural specialization pairs across the namespace first
    // (needed across all nodes so transitive direct-parent reduction sees intermediate parents).
    let mut structural_edges: HashSet<(usize, usize)> = HashSet::new();
    let mut all_candidates: Vec<CandidatePair> = Vec::new();
    let mut seen_unordered: HashSet<(usize, usize)> = HashSet::new();

    for i in 0..items.len() {
        for j in 0..items.len() {
            if i == j {
                continue;
            }
            if let Some(reason) = structural_specialization(
                &items[i].tokens,
                &items[i].token_set,
                &items[i].lower,
                &items[j].tokens,
                &items[j].token_set,
                &items[j].lower,
            ) {
                let cos = match (&items[i].vec, &items[j].vec) {
                    (Some(va), Some(vb)) => Some(cosine(va, vb)),
                    _ => None,
                };
                if let Some(sim) = cos {
                    if sim < opts.cosine_threshold {
                        continue;
                    }
                }
                structural_edges.insert((i, j));
                let pair_key = if i < j { (i, j) } else { (j, i) };
                if seen_unordered.insert(pair_key) {
                    all_candidates.push(CandidatePair {
                        spec_idx: i,
                        base_idx: j,
                        cosine: cos,
                        reason,
                        structural: true,
                    });
                }
            }
        }
    }

    // Step 2: Optional high-cosine pure-alias candidates (when embeddings exist and
    // alias_cosine_threshold < 1.0). Direction: longer/more-detailed label -> shorter canonical label.
    if opts.alias_cosine_threshold < 1.0 {
        for i in 0..items.len() {
            let Some(va) = items[i].vec.as_deref() else {
                continue;
            };
            if has_non_variant_prefix(&items[i].lower) {
                continue;
            }
            for j in (i + 1)..items.len() {
                if seen_unordered.contains(&(i, j)) {
                    continue;
                }
                if has_non_variant_prefix(&items[j].lower) {
                    continue;
                }
                let Some(vb) = items[j].vec.as_deref() else {
                    continue;
                };
                let sim = cosine(va, vb);
                if sim >= opts.alias_cosine_threshold {
                    // Point longer/more-specific label toward shorter/canonical label.
                    let (spec_idx, base_idx) = if items[i].label.len() >= items[j].label.len() {
                        (i, j)
                    } else {
                        (j, i)
                    };
                    seen_unordered.insert((i, j));
                    all_candidates.push(CandidatePair {
                        spec_idx,
                        base_idx,
                        cosine: Some(sim),
                        reason: "high_cosine_alias",
                        structural: false,
                    });
                }
            }
        }
    }

    // Step 3: Direct-parent (transitive) reduction on structural candidates.
    // If A -> B and B -> C both exist structurally (e.g. Llama-3.1-70B-Instruct -> Llama-3.1 -> Llama),
    // drop the shortcut A -> C so the hierarchy stays clean and we avoid redundant judge questions.
    let mut children_by_spec: HashMap<usize, Vec<usize>> = HashMap::new();
    for &(s, b) in &structural_edges {
        children_by_spec.entry(s).or_default().push(b);
    }

    let mut filtered: Vec<CandidatePair> = all_candidates
        .into_iter()
        .filter(|cand| {
            // Respect focus_node_ids (incremental ingest mode)
            if let Some(ref fset) = focus_set {
                let s_id = items[cand.spec_idx].id.as_str();
                let b_id = items[cand.base_idx].id.as_str();
                if !fset.contains(s_id) && !fset.contains(b_id) {
                    return false;
                }
            }
            // Skip pairs that already have a variant_of / alias_of edge in the DB
            let a = &items[cand.spec_idx].id;
            let b = &items[cand.base_idx].id;
            let key = if a <= b {
                (a.clone(), b.clone())
            } else {
                (b.clone(), a.clone())
            };
            if existing_pairs.contains(&key) {
                return false;
            }
            // Transitive direct-parent check for structural candidates
            if cand.structural {
                if let Some(mids) = children_by_spec.get(&cand.spec_idx) {
                    for &mid in mids {
                        if mid != cand.base_idx && structural_edges.contains(&(mid, cand.base_idx)) {
                            return false;
                        }
                    }
                }
            }
            true
        })
        .collect();

    // Sort highest-confidence structural/cosine pairs first for deterministic capping.
    filtered.sort_by(|a, b| {
        b.structural
            .cmp(&a.structural)
            .then_with(|| {
                b.cosine
                    .unwrap_or(0.0)
                    .total_cmp(&a.cosine.unwrap_or(0.0))
            })
            .then_with(|| items[a.spec_idx].label.cmp(&items[b.spec_idx].label))
            .then_with(|| items[a.base_idx].label.cmp(&items[b.base_idx].label))
    });
    if filtered.len() > opts.max_candidates {
        filtered.truncate(opts.max_candidates);
    }

    report.candidates_found = filtered.len();
    if filtered.is_empty() {
        report.duration_ms = t0.elapsed().as_millis() as u64;
        return Ok(report);
    }

    // Step 4: C1-batched judge evaluation (3-way choice: variant_of / alias_of / neither).
    let caps = judge.caps().await?;
    let batch_size = (caps.max_questions as usize).clamp(1, 12);
    let reason_opts = ReasonOpts {
        margin: c.default_margin(),
        ..Default::default()
    };

    // Lazily resolved canonical relation IDs (reused across runs without duplicating relation nodes).
    let mut variant_rel_id: Option<String> = None;
    let mut alias_rel_id: Option<String> = None;

    for chunk in filtered.chunks(batch_size) {
        let mut involved_indices: Vec<usize> = Vec::new();
        let mut seen_idx: HashSet<usize> = HashSet::new();
        for cand in chunk {
            if seen_idx.insert(cand.spec_idx) {
                involved_indices.push(cand.spec_idx);
            }
            if seen_idx.insert(cand.base_idx) {
                involved_indices.push(cand.base_idx);
            }
        }
        let state_nodes: Vec<serde_json::Value> = involved_indices
            .iter()
            .map(|&idx| {
                let it = &items[idx];
                json!({
                    "id": it.id,
                    "label": it.label,
                    "body": truncate_body(&it.body, 420),
                })
            })
            .collect();
        let state = json!({
            "namespace": ns,
            "task": "Classify whether entity A is a variant_of or alias_of entity B using ONLY their graph descriptions below.",
            "entities": state_nodes,
        });

        let mut qs = Questions::new();
        for (i, cand) in chunk.iter().enumerate() {
            let spec = &items[cand.spec_idx];
            let base = &items[cand.base_idx];
            qs = qs.choice(
                format!("v{i}"),
                format!(
                    "Based ONLY on the entity descriptions in state, how does '{}' (A) relate to '{}' (B)?",
                    spec.label, base.label
                ),
                &[
                    (
                        "variant_of",
                        "A is a specific version, snapshot, model size, configuration, ablation, or variant of B (NOT a sub-component, pipeline phase, analysis, metric, evaluator role, or broad category).",
                    ),
                    (
                        "alias_of",
                        "A and B are alternate names, abbreviations, or cited labels referring to the exact same entity or system.",
                    ),
                    (
                        "neither",
                        "Neither a variant nor an alias (e.g. a sub-component, phase, analysis, evaluator role, broad category, or distinct topic).",
                    ),
                ],
            );
        }

        let judgement = ask_logged(c.store(), judge.as_ref(), ns, &state, &qs, &reason_opts).await?;
        let did = judgement.decision_id.clone().unwrap_or_default();
        if !did.is_empty() {
            report.decision_ids.push(did.clone());
        }

        for (i, cand) in chunk.iter().enumerate() {
            let qid = format!("v{i}");
            let Some(ans) = judgement.answers.get(&qid) else {
                continue;
            };
            report.candidates_judged += 1;
            let spec = &items[cand.spec_idx];
            let base = &items[cand.base_idx];
            let winner = match &ans.value {
                AnswerValue::Choice(s) => s.as_str(),
                _ => "neither",
            };

            let accepted = matches!(winner, "variant_of" | "alias_of")
                && ans.gate == Gate::Accepted
                && ans.probability >= threshold;

            let mut edge_id = None;
            if accepted {
                if !opts.dry_run {
                    let rel_id = if winner == "variant_of" {
                        if let Some(ref id) = variant_rel_id {
                            id.clone()
                        } else {
                            let id = match c.store().find_relation_by_label(ns, "variant_of").await? {
                                Some(existing) => existing,
                                None => c.relation("variant_of", VARIANT_OF_BODY).await?,
                            };
                            variant_rel_id = Some(id.clone());
                            id
                        }
                    } else if let Some(ref id) = alias_rel_id {
                        id.clone()
                    } else {
                        let id = match c.store().find_relation_by_label(ns, "alias_of").await? {
                            Some(existing) => existing,
                            None => c.relation("alias_of", ALIAS_OF_BODY).await?,
                        };
                        alias_rel_id = Some(id.clone());
                        id
                    };

                    let cos_str = cand
                        .cosine
                        .map(|v| format!(", cosine={v:.3}"))
                        .unwrap_or_default();
                    let ev = json!({
                        "note": format!(
                            "Judge-verified {winner} (p={:.3}, margin={:.3}{cos_str}, prefilter={})",
                            ans.probability, ans.margin, cand.reason
                        ),
                        "decision_id": did,
                        "auto_linked": "variant_linker",
                    });
                    let mut edge = Edge {
                        status: EdgeStatus::Confirmed,
                        weight: 0.85,
                        evidence: Some(ev.to_string()),
                        ..Edge::proposed(&spec.id, &rel_id, &base.id)
                    };
                    // Explicit structural bridge is timeless unless later superseded.
                    edge.valid_from = None;
                    edge.valid_until = None;
                    let eid = c.add_edge(edge).await?;
                    c.store()
                        .set_edge_judgement(ns, &eid, ans.probability, EdgeStatus::Confirmed.as_str())
                        .await?;
                    edge_id = Some(eid);
                }

                if winner == "variant_of" {
                    report.variant_links_created += 1;
                } else {
                    report.alias_links_created += 1;
                }
            } else {
                report.rejected_by_judge += 1;
            }

            report.links.push(VariantLinkRecord {
                specific_id: spec.id.clone(),
                specific_label: spec.label.clone(),
                base_id: base.id.clone(),
                base_label: base.label.clone(),
                verdict: winner.to_string(),
                probability: ans.probability,
                margin: ans.margin,
                cosine: cand.cosine,
                prefilter_reason: cand.reason.to_string(),
                edge_id,
                decision_id: did.clone(),
                created: accepted && !opts.dry_run,
            });
        }
    }

    report.duration_ms = t0.elapsed().as_millis() as u64;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(spec: &str, base: &str) -> Option<&'static str> {
        let st = tokenize_alnum(spec);
        let ss: HashSet<String> = st.iter().cloned().collect();
        let bt = tokenize_alnum(base);
        let bs: HashSet<String> = bt.iter().cloned().collect();
        structural_specialization(&st, &ss, &spec.to_lowercase(), &bt, &bs, &base.to_lowercase())
    }

    #[test]
    fn structural_specialization_matches_versions_qualifiers_and_citations() {
        assert_eq!(check("gpt-4o-mini-2024-07-18", "GPT-4o-mini"), Some("token_specialization"));
        assert_eq!(check("GPT-4o-mini", "GPT-4o"), Some("token_specialization"));
        assert_eq!(check("GPT-4o", "GPT-4"), Some("prefix_extension"));
        assert_eq!(check("gpt-4o-2024-11-20", "GPT-4"), Some("prefix_extension"));
        assert_eq!(check("Llama-3.1-70B-Instruct", "Llama-3.1"), Some("token_specialization"));
        assert_eq!(check("Mem0g", "Mem0"), Some("prefix_extension"));
        assert_eq!(check("A-Mem (Xu et al., 2025)", "A-Mem"), Some("token_specialization"));
        assert_eq!(check("LangMem (Hot Path)", "LangMem"), Some("token_specialization"));
        assert_eq!(check("LightRAG -Low Variant", "LightRAG"), Some("token_specialization"));
    }

    #[test]
    fn structural_specialization_blocks_siblings_generics_and_boilerplate() {
        // Siblings never match each other
        assert_eq!(check("GPT-3.5", "GPT-4"), None);
        assert_eq!(check("GPT-4", "GPT-3.5"), None);
        assert_eq!(check("Llama-3.1-8B-Instruct", "Llama-3.1-70B-Instruct"), None);
        // Generic single-word bases blocked
        assert_eq!(check("Knowledge Graph", "Graph"), None);
        assert_eq!(check("Language Model", "Model"), None);
        // Boilerplate prefixes blocked
        assert_eq!(check("Future work: optimizing Mem0 latency", "Mem0"), None);
        assert_eq!(check("Figure 2 (Mem0 architecture)", "Mem0"), None);
        // Trivial English plural blocked
        assert_eq!(check("Transformers", "Transformer"), None);
    }
}
