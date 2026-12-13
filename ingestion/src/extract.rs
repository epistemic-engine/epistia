//! Graph-aware LLM extraction, multi-pass gleaning, normalized quote-span anchoring,
//! and 1-retry JSON resilience.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::context::GraphContext;
use crate::llm::Llm;
use crate::units::ReadingUnit;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedNode {
    pub kind: String,
    pub label: String,
    pub body: String,
    /// Optional short verbatim quote (1-2 sentences) from the source grounding this node.
    #[serde(default)]
    pub quote: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedEdge {
    pub src: String,
    pub rel_label: String,
    /// General meaning of the relation type (reused across edges sharing the same label+body).
    #[serde(default)]
    pub rel_body: Option<String>,
    /// Edge-specific detail or qualification stored on `edge.evidence.note`.
    #[serde(default)]
    pub note: Option<String>,
    /// Optional short verbatim quote (1-2 sentences) from the source supporting this relation.
    #[serde(default)]
    pub quote: Option<String>,
    /// Optional ISO-8601 real-world validity start (`YYYY`, `YYYY-MM`, or `YYYY-MM-DD`),
    /// populated ONLY when explicitly stated in the source text.
    #[serde(default)]
    pub valid_from: Option<String>,
    /// Optional ISO-8601 real-world validity exclusive end (`YYYY`, `YYYY-MM`, or `YYYY-MM-DD`),
    /// populated ONLY when explicitly stated in the source text.
    #[serde(default)]
    pub valid_until: Option<String>,
    /// Optional structured scope/qualifier metadata JSON object (e.g. `{"dataset": "MuSiQue", "metric": "R@5"}`),
    /// populated ONLY when explicitly stated in the source text.
    #[serde(default)]
    pub props: Option<serde_json::Value>,
    pub dst: String,
}

/// Sanitize LLM-extracted `edge.props` into a clean flat JSON object of scalar values
/// (strings, numbers, booleans). Drops nulls, empty strings, nested objects/arrays, and
/// caps key count (<= 8) and string length (<= 120 chars) so malformed LLM JSON never
/// fails ingestion.
pub fn sanitize_edge_props(raw: Option<&serde_json::Value>) -> Option<serde_json::Value> {
    let obj = raw?.as_object()?;
    let mut clean = serde_json::Map::new();
    for (k, v) in obj {
        if clean.len() >= 8 {
            break;
        }
        let key = k.trim().to_ascii_lowercase();
        if key.is_empty()
            || key.len() > 48
            || !key
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            continue;
        }
        let val = match v {
            serde_json::Value::String(s) => {
                let t = s.trim();
                if t.is_empty() {
                    continue;
                }
                let capped: String = t.chars().take(120).collect();
                serde_json::Value::String(capped)
            }
            serde_json::Value::Number(n) => serde_json::Value::Number(n.clone()),
            serde_json::Value::Bool(b) => serde_json::Value::Bool(*b),
            _ => continue,
        };
        clean.insert(key, val);
    }
    if clean.is_empty() {
        None
    } else {
        Some(serde_json::Value::Object(clean))
    }
}

/// Canonical normalized key for an edge's `props` scope so edges differing by qualifier
/// (e.g. `dataset: "MuSiQue"` vs `dataset: "2WikiMultiHopQA"`) are preserved distinctly.
pub fn canonical_props_key(props: Option<&serde_json::Value>) -> String {
    let Some(serde_json::Value::Object(map)) = props else {
        return String::new();
    };
    let mut pairs: Vec<(String, String)> = map
        .iter()
        .map(|(k, v)| {
            let vs = match v {
                serde_json::Value::String(s) => s.trim().to_ascii_lowercase(),
                other => other.to_string().to_ascii_lowercase(),
            };
            (k.to_ascii_lowercase(), vs)
        })
        .collect();
    pairs.sort();
    pairs
        .into_iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join("&")
}

/// Scope qualifier keys that distinguish separate edges sharing the same `(src, rel_label, dst)`.
pub const DEFAULT_EDGE_SCOPE_KEYS: &[&str] = &[
    "dataset",
    "metric",
    "condition",
    "scope",
    "jurisdiction",
    "setting",
    "version",
    "split",
];

/// True iff two edge `props` maps do NOT disagree on any shared scope key
/// (`dataset`, `metric`, `condition`, `scope`, `jurisdiction`, `setting`, `version`, `split`).
pub fn edge_props_scope_compatible(
    a: Option<&serde_json::Value>,
    b: Option<&serde_json::Value>,
) -> bool {
    let (Some(serde_json::Value::Object(ma)), Some(serde_json::Value::Object(mb))) = (a, b) else {
        return true;
    };
    for key in DEFAULT_EDGE_SCOPE_KEYS {
        if let (Some(va), Some(vb)) = (ma.get(*key), mb.get(*key)) {
            let sa = match va {
                serde_json::Value::String(s) => s.trim().to_ascii_lowercase(),
                other => other.to_string().to_ascii_lowercase(),
            };
            let sb = match vb {
                serde_json::Value::String(s) => s.trim().to_ascii_lowercase(),
                other => other.to_string().to_ascii_lowercase(),
            };
            if sa != sb {
                return false;
            }
        }
    }
    true
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Extraction {
    #[serde(default)]
    pub nodes: Vec<ExtractedNode>,
    #[serde(default)]
    pub edges: Vec<ExtractedEdge>,
}

const EXTRACT_SYSTEM_PROMPT: &str = r#"You extract thorough, high-density structured knowledge from a Markdown section into a Knowledge Graph so that a reader could faithfully reconstruct the section's ideas, methods, findings, and reasoning from the graph alone.
Return ONLY valid JSON (no prose, no markdown fences) of the form:
{
  "nodes": [
    {"kind": "topic|claim|document", "label": "short canonical name", "body": "1-3 concise, information-dense sentences preserving exact mechanisms, parameters, numbers, and conditions", "quote": "short verbatim 1-2 sentence quote from the text"}
  ],
  "edges": [
    {"src": "node label", "rel_label": "short generic relation type", "rel_body": "general meaning of this relation type (direction: subject->object)", "note": "edge-specific numbers, metrics, conditions, or qualifications", "props": {"dataset": "optional benchmark/dataset name", "metric": "optional metric name", "condition": "optional explicit scope/setting"}, "quote": "short verbatim 1-2 sentence quote supporting this edge", "valid_from": "optional ISO-8601 date/year ONLY if explicitly stated in text, else null", "valid_until": "optional ISO-8601 end date/year ONLY if explicitly stated in text, else null", "dst": "node label"}
  ]
}
Rules:
- Extract ALL substantive knowledge in this section — do NOT compress the section into a shallow 5-node summary. Use ONLY these 3 minimal structural node kinds:
  * `topic`: ANY subject, thing, or idea discussed in the text — systems, frameworks, models, servers, people, organizations, datasets, benchmarks, algorithms, architectures, pipeline stages, techniques, metrics, or concepts. Do NOT invent extra domain kinds; express domain types (e.g. framework, benchmark, server) via `body` or `is_a` / `type_of` edges.
  * `claim`: standalone empirical results, benchmark scores (preserve exact percentages, latencies, costs, dataset names), hypotheses, design rationales, trade-offs, failure modes, and stated limitations that carry detail beyond a single edge.
  * `document`: explicit papers, tables, sections, or milestones when referenced directly as nodes.
- Build CONNECTED multi-hop chains (e.g. mechanism -> component -> dataset -> empirical result; limitation -> root cause; method -> outperforms -> baseline with numbers in `note`), NOT just a flat star graph around the title.
- If "Existing Knowledge Graph Context" is provided:
  1. REUSE exact existing node labels whenever the text refers to the same topic (do NOT invent near-duplicate spellings).
  2. You do NOT need to re-emit unchanged existing nodes in `nodes` — reference existing node labels directly in `edges.src` or `edges.dst`.
  3. Do NOT duplicate relations already listed in Existing Knowledge Graph Context, UNLESS the new text adds a genuinely new relation, new quantitative detail, or contradicts an existing one (always emit contradicting claims as edges!).
- Keep `rel_label` short and generic (e.g. `uses`, `consists_of`, `outperforms`, `evaluated_on`, `inspired_by`, `mitigates`, `limited_by`, `contradicts`, `part_of`, `is_a`), put the general relation-type definition in `rel_body`, and put edge-specific numbers/conditions in `note`.
- Scoped `edge.props`: whenever a relation (especially `outperforms`, `evaluated_on`, `achieves`, `applies_to`, `has_rate`, `limited_by`, or any conditional result) holds under an EXPLICITLY stated qualifier such as a benchmark `dataset`, evaluation `metric`, `condition`, `scope`, `jurisdiction`, `setting`, or `version`, emit concise flat scalar key/value pairs in `props` (e.g. `{"dataset": "MuSiQue", "metric": "R@5"}` or `{"dataset": "LOCOMO"}`); omit `props` or set `null` when no qualifier is stated. Do NOT collapse two results on DIFFERENT datasets/metrics into one edge — emit a separate scoped edge for each distinct dataset/condition!
- Language fidelity: ALWAYS write `label`, `body`, `note`, and `quote` in the exact `Output Language` specified in the prompt (or the source text's own language if unspecified). NEVER translate or drift into another language. Keep `kind` (`topic|claim|document`) and canonical `rel_label` (short generic snake_case) consistent.
- NEVER emit `kind: "label"` or `kind: "relation"` in `nodes`.
- Only set `valid_from` / `valid_until` (ISO-8601 `YYYY`, `YYYY-MM`, or `YYYY-MM-DD`) when the text EXPLICITLY states a time period for that relation; otherwise omit or set `null` (NEVER invent or guess dates, and NEVER copy paper citation/publication years like "Smith et al. (2023)" onto timeless technical facts). `valid_until` is EXCLUSIVE: for a bounded year/month like "in 2024", emit `valid_from: "2024-01-01"` and `valid_until: "2025-01-01"` (never identical `valid_from` and `valid_until`).
- Only extract claims grounded in the provided text; keep `quote` verbatim from the text (1-2 sentences max)."#;

const GLEAN_SYSTEM_PROMPT: &str = r#"You are performing a completeness-gleaning pass over a Markdown section whose first-pass knowledge graph extraction is shown below.
Your job is to find IMPORTANT substantive knowledge from the section that was MISSED in the first pass — especially:
- concrete empirical results, numbers, metrics, datasets, or baseline comparisons (`claim`),
- specific algorithmic/architectural steps, parameters, models, benchmarks, or intermediate mechanisms (`topic`),
- stated limitations, assumptions, failure modes, or trade-offs (`claim`),
- missing links between already-extracted nodes (multi-hop chains, comparisons, causes/effects).
Return ONLY valid JSON of the form {"nodes":[...],"edges":[...]}.
Rules:
- Do NOT repeat nodes or edges already listed under "Already Extracted From This Section" or "Existing Knowledge Graph Context".
- Reuse exact labels from either list when adding new edges to existing nodes.
- If nothing substantive was missed, return {"nodes":[],"edges":[]}.
- Same minimal schema (`kind`: `topic|claim|document`) and grounding rules: `body` 1-3 dense sentences, generic `rel_label`/`rel_body`, edge-specific numbers in `note`, optional flat scalar scope `props` (e.g. `dataset`, `metric`, `condition`) when explicitly stated, verbatim `quote` (1-2 sentences max), strictly follow the prompt's `Output Language` for all `label`/`body`/`note`/`quote` fields (never drift languages), NEVER emit `kind: "label"` or `kind: "relation"`."#;

const AUTO_SPLIT_MIN_BYTES: usize = 1_200;
const AUTO_SPLIT_MAX_DEPTH: usize = 2;

fn is_truncation_error(err: &str) -> bool {
    let l = err.to_ascii_lowercase();
    l.contains("eof while parsing")
        || l.contains("unexpected end")
        || l.contains("unterminated")
        || l.contains("no closing brace")
}

fn snap_char_boundary_up(text: &str, mut idx: usize) -> usize {
    while idx < text.len() && !text.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn snap_char_boundary_down(text: &str, mut idx: usize) -> usize {
    if idx > text.len() {
        idx = text.len();
    }
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn find_clean_midpoint(text: &str) -> Option<usize> {
    let len = text.len();
    if len < AUTO_SPLIT_MIN_BYTES {
        return None;
    }
    let mid = len / 2;
    let lo = snap_char_boundary_up(text, len / 4);
    let hi = snap_char_boundary_down(text, (len * 3) / 4);
    if lo >= hi {
        return None;
    }

    // 1) Prefer blank-line paragraph break closest to midpoint.
    let mut best_para: Option<(usize, usize)> = None;
    let mut search_from = lo;
    while let Some(rel) = text[search_from..hi].find("\n\n") {
        let cut = search_from + rel + 2;
        let dist = cut.abs_diff(mid);
        if best_para.is_none_or(|(_, d)| dist < d) {
            best_para = Some((cut, dist));
        }
        search_from = cut;
        if search_from >= hi {
            break;
        }
    }
    if let Some((cut, _)) = best_para {
        if cut > 0 && cut < len {
            return Some(cut);
        }
    }

    // 2) Next prefer single newline closest to midpoint (critical for dense Markdown tables).
    let mut best_line: Option<(usize, usize)> = None;
    let mut pos = 0usize;
    for line in text.split_inclusive('\n') {
        pos += line.len();
        if pos >= lo && pos <= hi {
            let dist = pos.abs_diff(mid);
            if best_line.is_none_or(|(_, d)| dist < d) {
                best_line = Some((pos, dist));
            }
        }
    }
    if let Some((cut, _)) = best_line {
        if cut > 0 && cut < len {
            return Some(cut);
        }
    }

    // 3) Fallback: nearest UTF-8 char boundary around midpoint.
    let mut cut = mid;
    while cut < len && !text.is_char_boundary(cut) {
        cut += 1;
    }
    if cut > 0 && cut < len {
        Some(cut)
    } else {
        None
    }
}

fn split_unit_in_half(unit: &ReadingUnit) -> Option<(ReadingUnit, ReadingUnit)> {
    let cut = find_clean_midpoint(&unit.text)?;
    let left_text = &unit.text[..cut];
    let right_text = &unit.text[cut..];
    if left_text.trim().is_empty() || right_text.trim().is_empty() {
        return None;
    }
    let tail_chars: Vec<char> = left_text.trim().chars().collect();
    let bridge = if tail_chars.len() > 450 {
        tail_chars[tail_chars.len() - 450..].iter().collect::<String>()
    } else {
        left_text.trim().to_string()
    };

    let left = ReadingUnit {
        heading: format!("{} [a]", unit.heading),
        text: left_text.to_string(),
        char_start: unit.char_start,
        char_end: unit.char_start + cut,
        prev_context: unit.prev_context.clone(),
        doc_outline: unit.doc_outline.clone(),
        source_language: unit.source_language.clone(),
    };
    let right = ReadingUnit {
        heading: format!("{} [b]", unit.heading),
        text: right_text.to_string(),
        char_start: unit.char_start + cut,
        char_end: unit.char_end,
        prev_context: if bridge.is_empty() {
            unit.prev_context.clone()
        } else {
            Some(bridge)
        },
        doc_outline: unit.doc_outline.clone(),
        source_language: unit.source_language.clone(),
    };
    Some((left, right))
}

fn merge_extractions(mut base: Extraction, extra: Extraction) -> Extraction {
    let mut seen_nodes: HashSet<String> = base
        .nodes
        .iter()
        .map(|n| n.label.trim().to_lowercase())
        .collect();
    let edge_key = |e: &ExtractedEdge| {
        let clean_props = sanitize_edge_props(e.props.as_ref());
        (
            e.src.trim().to_lowercase(),
            e.rel_label.trim().to_lowercase(),
            e.dst.trim().to_lowercase(),
            e.valid_from.as_deref().map(str::trim).unwrap_or("").to_string(),
            e.valid_until.as_deref().map(str::trim).unwrap_or("").to_string(),
            canonical_props_key(clean_props.as_ref()),
        )
    };
    let mut seen_edges: HashSet<(String, String, String, String, String, String)> =
        base.edges.iter().map(&edge_key).collect();

    for n in extra.nodes {
        let k = n.label.trim().to_lowercase();
        if !k.is_empty() && seen_nodes.insert(k) {
            base.nodes.push(n);
        }
    }
    for e in extra.edges {
        let k = edge_key(&e);
        if !k.0.is_empty() && !k.1.is_empty() && !k.2.is_empty() && seen_edges.insert(k) {
            base.edges.push(e);
        }
    }
    base
}

fn extract_first_pass_resilient<'a>(
    llm: &'a dyn Llm,
    unit: &'a ReadingUnit,
    ctx_block: &'a str,
    depth: usize,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Extraction, String>> + Send + 'a>> {
    Box::pin(async move {
        let user_prompt = format_unit_prompt(unit, ctx_block, None);
        let raw = llm.complete(EXTRACT_SYSTEM_PROMPT, &user_prompt).await?;
        match parse_extraction(&raw) {
            Ok(ex) => Ok(ex),
            Err(first_err) => {
                // If output was truncated by LLM max_tokens, immediately divide-and-conquer
                // instead of burning a retry on the exact same oversized unit.
                if is_truncation_error(&first_err) && depth < AUTO_SPLIT_MAX_DEPTH {
                    if let Some((left, right)) = split_unit_in_half(unit) {
                        let l_res = extract_first_pass_resilient(llm, &left, ctx_block, depth + 1).await;
                        let r_res = extract_first_pass_resilient(llm, &right, ctx_block, depth + 1).await;
                        return match (l_res, r_res) {
                            (Ok(l), Ok(r)) => Ok(merge_extractions(l, r)),
                            (Ok(l), Err(_)) => Ok(l),
                            (Err(_), Ok(r)) => Ok(r),
                            (Err(le), Err(re)) => Err(format!(
                                "auto-split extraction failed on both halves: left=({le}); right=({re})"
                            )),
                        };
                    }
                }

                // Non-truncation JSON glitch: single repair retry.
                let repair_prompt = format!(
                    "Your previous output was not valid JSON ({first_err}).\nReturn ONLY a single valid JSON object matching {{\"nodes\":[...],\"edges\":[...]}} for the section below.\n\n{user_prompt}"
                );
                let retry_raw = llm.complete(EXTRACT_SYSTEM_PROMPT, &repair_prompt).await?;
                match parse_extraction(&retry_raw) {
                    Ok(ex) => Ok(ex),
                    Err(second_err) => {
                        if is_truncation_error(&second_err) && depth < AUTO_SPLIT_MAX_DEPTH {
                            if let Some((left, right)) = split_unit_in_half(unit) {
                                let l_res = extract_first_pass_resilient(llm, &left, ctx_block, depth + 1).await;
                                let r_res = extract_first_pass_resilient(llm, &right, ctx_block, depth + 1).await;
                                match (l_res, r_res) {
                                    (Ok(l), Ok(r)) => return Ok(merge_extractions(l, r)),
                                    (Ok(l), Err(_)) => return Ok(l),
                                    (Err(_), Ok(r)) => return Ok(r),
                                    (Err(_), Err(_)) => {}
                                }
                            }
                        }
                        Err(format!(
                            "extraction JSON failed after 1 retry: {second_err} (first error: {first_err})"
                        ))
                    }
                }
            }
        }
    })
}

const NOTE_EXTRACT_SYSTEM_PROMPT: &str = r#"You absorb a short operational memory note (decision, fact, architecture change, preference, or incident) into an existing Knowledge Graph.
Return ONLY valid JSON (no prose, no markdown fences) of the form:
{
  "nodes": [
    {"kind": "topic|claim|document", "label": "short canonical name", "body": "1-2 concise factual sentences", "quote": "short verbatim quote from the note"}
  ],
  "edges": [
    {"src": "node label", "rel_label": "short generic snake_case relation", "rel_body": "general meaning of this relation type (subject->object)", "note": "optional edge-specific detail/number/condition", "quote": "short verbatim quote supporting this edge", "valid_from": "optional ISO-8601 date ONLY if stated or anchored via reference date (e.g. 'starting today'/'from now'), else null", "valid_until": "optional ISO-8601 exclusive end date ONLY if explicitly stated, else null", "dst": "node label"}
  ]
}
Rules:
- Reuse EXACT existing node labels and known relation labels from "Existing Knowledge Graph Context" whenever referring to the same entity or relation (do NOT invent near-duplicate spellings).
- You do NOT need to re-emit unchanged existing nodes in `nodes` — reference their exact labels directly in `edges.src` or `edges.dst`.
- Only emit facts and relations EXPLICITLY grounded in the note text — never speculate or invent background trivia.
- If the note updates, moves, replaces, or contradicts an existing fact in context, ALWAYS emit the new relation clearly (and set `valid_from` to the Document reference date if the note states "starting today" / "now" / "voortaan" / "vanaf nu" or gives a date).
- Keep `kind` strictly within `topic|claim|document`. NEVER emit `kind: "label"` or `kind: "relation"` in `nodes`.
- Keep all `label`, `body`, `note`, and `quote` values in the note's original language."#;

fn build_context_with_temporal_anchors(
    unit: &ReadingUnit,
    ctx: &GraphContext,
    max_context_chars: usize,
) -> String {
    let mut ctx_block = ctx.format_for_prompt(max_context_chars);
    if let Some(ref_date) = ctx.reference_date.as_deref() {
        if let Some(anchors) = crate::temporal::format_temporal_anchors(&unit.text, ref_date) {
            ctx_block.push_str(&anchors);
        }
    }
    ctx_block
}

/// Extract structured nodes & grounded relations from a short operational memory note
/// using existing graph context and a concise memory-tailored prompt.
pub async fn extract_memory_note(
    llm: &dyn Llm,
    unit: &ReadingUnit,
    ctx: &GraphContext,
    max_context_chars: usize,
) -> Result<Extraction, String> {
    let ctx_block = build_context_with_temporal_anchors(unit, ctx, max_context_chars);
    let user_prompt = format_unit_prompt(unit, &ctx_block, None);
    complete_extraction_with_retry(llm, NOTE_EXTRACT_SYSTEM_PROMPT, &user_prompt).await
}

async fn complete_extraction_with_retry(
    llm: &dyn Llm,
    system_prompt: &str,
    user_prompt: &str,
) -> Result<Extraction, String> {
    let raw = llm.complete(system_prompt, user_prompt).await?;
    match parse_extraction(&raw) {
        Ok(ex) => Ok(ex),
        Err(first_err) => {
            let repair_prompt = format!(
                "Your previous output was not valid JSON ({first_err}).\nReturn ONLY a single valid JSON object matching {{\"nodes\":[...],\"edges\":[...]}} for the section below.\n\n{user_prompt}"
            );
            let retry_raw = llm.complete(system_prompt, &repair_prompt).await?;
            parse_extraction(&retry_raw)
                .map_err(|e| format!("extraction JSON failed after 1 retry: {e} (first error: {first_err})"))
        }
    }
}

/// Extract nodes & edges for one reading unit (single pass), conditioned on `ctx`.
/// Retries once with the parse error if the LLM produces malformed JSON (N9).
pub async fn extract_unit(
    llm: &dyn Llm,
    unit: &ReadingUnit,
    ctx: &GraphContext,
    max_ctx_chars: usize,
) -> Result<Extraction, String> {
    extract_unit_with_passes(llm, unit, ctx, max_ctx_chars, 1).await
}

fn format_unit_prompt(unit: &ReadingUnit, ctx_block: &str, already_block: Option<&str>) -> String {
    let mut prompt = String::with_capacity(unit.text.len() + ctx_block.len() + 512);
    if let Some(lang) = unit.source_language.as_deref().filter(|s| !s.trim().is_empty()) {
        prompt.push_str(&format!(
            "Output Language: {lang} (write ALL node labels, bodies, and edge notes strictly in {lang}; do NOT switch to any other language).\n\n"
        ));
    }
    if let Some(outline) = unit.doc_outline.as_deref().filter(|s| !s.trim().is_empty()) {
        prompt.push_str("Document Outline (for global context only):\n");
        prompt.push_str(outline);
        prompt.push_str("\n\n");
    }
    if !ctx_block.is_empty() {
        prompt.push_str(ctx_block);
        if !ctx_block.ends_with('\n') {
            prompt.push('\n');
        }
    }
    if let Some(already) = already_block {
        prompt.push_str(already);
        if !already.ends_with('\n') {
            prompt.push('\n');
        }
    }
    if let Some(prev) = unit.prev_context.as_deref().filter(|s| !s.trim().is_empty()) {
        prompt.push_str(
            "Previous Unit Context (READ-ONLY — use ONLY to resolve pronouns or references like \"this method\" or \"it\"; do NOT re-extract facts already stated here):\n",
        );
        prompt.push_str(prev);
        prompt.push_str("\n\n");
    }
    prompt.push_str(&format!("Section: {}\n\nText:\n{}", unit.heading, unit.text));
    prompt
}

/// Extract nodes & edges for one reading unit with `passes` (1 = initial pass only,
/// 2+ = initial pass followed by completeness-gleaning passes that capture missed
/// facts, numbers, mechanisms, limitations, and inter-node links).
pub async fn extract_unit_with_passes(
    llm: &dyn Llm,
    unit: &ReadingUnit,
    ctx: &GraphContext,
    max_ctx_chars: usize,
    passes: usize,
) -> Result<Extraction, String> {
    let ctx_block = build_context_with_temporal_anchors(unit, ctx, max_ctx_chars);

    let mut merged = extract_first_pass_resilient(llm, unit, &ctx_block, 0).await?;
    let total_passes = passes.max(1);
    if total_passes == 1 {
        return Ok(merged);
    }

    let mut seen_nodes: HashSet<String> = merged
        .nodes
        .iter()
        .map(|n| n.label.trim().to_lowercase())
        .collect();
    let edge_dedup_key = |e: &ExtractedEdge| {
        let clean_props = sanitize_edge_props(e.props.as_ref());
        (
            e.src.trim().to_lowercase(),
            e.rel_label.trim().to_lowercase(),
            e.dst.trim().to_lowercase(),
            e.valid_from.as_deref().map(str::trim).unwrap_or("").to_string(),
            e.valid_until.as_deref().map(str::trim).unwrap_or("").to_string(),
            canonical_props_key(clean_props.as_ref()),
        )
    };
    let mut seen_edges: HashSet<(String, String, String, String, String, String)> = merged
        .edges
        .iter()
        .map(&edge_dedup_key)
        .collect();

    for _pass in 2..=total_passes {
        let mut already = String::from("Already Extracted From This Section:\nNodes:\n");
        for n in &merged.nodes {
            already.push_str(&format!("- [{}] {}: {}\n", n.kind, n.label, n.body));
        }
        already.push_str("Edges:\n");
        for e in &merged.edges {
            if let Some(note) = e.note.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                already.push_str(&format!("- {} --[{}]--> {} ({})\n", e.src, e.rel_label, e.dst, note));
            } else {
                already.push_str(&format!("- {} --[{}]--> {}\n", e.src, e.rel_label, e.dst));
            }
        }
        let glean_prompt = format_unit_prompt(unit, &ctx_block, Some(&already));

        // Best-effort gleaning: if pass 2 fails to parse, keep pass 1 rather than dropping the unit.
        let Ok(extra) = complete_extraction_with_retry(llm, GLEAN_SYSTEM_PROMPT, &glean_prompt).await else {
            break;
        };
        let mut added_any = false;
        for n in extra.nodes {
            let key = n.label.trim().to_lowercase();
            if !key.is_empty() && seen_nodes.insert(key) {
                merged.nodes.push(n);
                added_any = true;
            }
        }
        for e in extra.edges {
            let key = edge_dedup_key(&e);
            if !key.0.is_empty() && !key.1.is_empty() && !key.2.is_empty() && seen_edges.insert(key) {
                merged.edges.push(e);
                added_any = true;
            }
        }
        if !added_any {
            break;
        }
    }

    Ok(merged)
}

/// Parse LLM JSON, tolerating markdown fences or surrounding prose.
pub fn parse_extraction(content: &str) -> Result<Extraction, String> {
    let trimmed = content.trim();
    let candidate = if trimmed.starts_with('{') && trimmed.ends_with('}') {
        trimmed.to_string()
    } else {
        let start = trimmed.find('{').ok_or("no JSON object in llm output")?;
        let end = trimmed.rfind('}').ok_or("no closing brace")?;
        trimmed[start..=end].to_string()
    };
    serde_json::from_str(&candidate).map_err(|e| format!("extraction JSON: {e}"))
}

/// Normalize whitespace, ASCII case, and stray spaces before punctuation (e.g.
/// LaTeX-HTML `"update ."` -> `"update."`), returning the normalized string and
/// a per-byte mapping back to `(orig_start, orig_end)` UTF-8 byte offsets in `s`.
fn normalize_with_offsets(s: &str) -> (String, Vec<(usize, usize)>) {
    let mut norm = String::with_capacity(s.len());
    let mut map: Vec<(usize, usize)> = Vec::with_capacity(s.len());
    let mut last_was_space = false;

    for (idx, ch) in s.char_indices() {
        let end = idx + ch.len_utf8();
        if ch.is_whitespace() {
            if !norm.is_empty() && !last_was_space {
                norm.push(' ');
                map.push((idx, end));
                last_was_space = true;
            }
            continue;
        }
        // Collapse optional space before punctuation (common in arXiv HTML/PDF conversions).
        if matches!(ch, '.' | ',' | ';' | ':' | '?' | '!' | ')' | ']') && last_was_space {
            norm.pop();
            map.pop();
        }
        last_was_space = false;
        let lowered = ch.to_ascii_lowercase();
        norm.push(lowered);
        for _ in 0..lowered.len_utf8() {
            map.push((idx, end));
        }
    }
    while norm.ends_with(' ') {
        norm.pop();
        map.pop();
    }
    (norm, map)
}

fn find_normalized_span(haystack: &str, needle: &str) -> Option<(usize, usize)> {
    let (norm_q, _) = normalize_with_offsets(needle);
    if norm_q.len() < 8 {
        return None;
    }
    let (norm_h, map) = normalize_with_offsets(haystack);
    let pos = norm_h.find(&norm_q)?;
    let start = map[pos].0;
    let end = map[pos + norm_q.len() - 1].1;
    if start < end && haystack.is_char_boundary(start) && haystack.is_char_boundary(end) {
        Some((start, end))
    } else {
        None
    }
}

/// Locate a short verbatim `quote` inside `markdown` (preferring the unit's
/// byte range `[unit_start..unit_end]` first, with whitespace/punctuation-space
/// normalized fallback, then anywhere in `markdown`), falling back to
/// `(unit_start, unit_end)` if the quote was heavily paraphrased.
pub fn find_quote_span(
    markdown: &str,
    quote: Option<&str>,
    unit_start: usize,
    unit_end: usize,
) -> (i64, i64) {
    let u_start = unit_start.min(markdown.len());
    let u_end = unit_end.min(markdown.len()).max(u_start);
    if let Some(q) = quote.map(str::trim).filter(|s| s.len() >= 8) {
        let unit_slice = &markdown[u_start..u_end];
        if let Some(rel) = unit_slice.find(q) {
            let s = u_start + rel;
            return (s as i64, (s + q.len()) as i64);
        }
        if let Some((rel_s, rel_e)) = find_normalized_span(unit_slice, q) {
            return ((u_start + rel_s) as i64, (u_start + rel_e) as i64);
        }
        if let Some(abs) = markdown.find(q) {
            return (abs as i64, (abs + q.len()) as i64);
        }
        if let Some((abs_s, abs_e)) = find_normalized_span(markdown, q) {
            return (abs_s as i64, abs_e as i64);
        }
    }
    (u_start as i64, u_end as i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;

    struct TruncatingDenseLlm;

    #[async_trait]
    impl Llm for TruncatingDenseLlm {
        fn model(&self) -> &str {
            "truncating-mock"
        }
        async fn complete(&self, _system: &str, user: &str) -> Result<String, String> {
            let text = user.split("\nText:\n").nth(1).unwrap_or(user);
            if text.len() > 1_100 {
                // Simulate hitting max_tokens mid-JSON array (EOF while parsing a list).
                return Ok(r#"{"nodes":[{"kind":"topic","label":"Partial","body":"cut off"#.into());
            }
            if text.contains("RowAlpha") {
                Ok(serde_json::json!({
                    "nodes": [{"kind": "topic", "label": "AlphaMetric", "body": "First half table result."}],
                    "edges": [{"src": "AlphaMetric", "rel_label": "evaluated_on", "dst": "BenchX"}]
                })
                .to_string())
            } else {
                Ok(serde_json::json!({
                    "nodes": [{"kind": "topic", "label": "BetaMetric", "body": "Second half table result."}],
                    "edges": [{"src": "BetaMetric", "rel_label": "evaluated_on", "dst": "BenchX"}]
                })
                .to_string())
            }
        }
    }

    #[tokio::test]
    async fn auto_split_recovers_all_facts_from_truncated_dense_table_unit() {
        let mut dense_table = String::from("| Metric | Score | Notes |\n|---|---|---|\n");
        for i in 0..20 {
            dense_table.push_str(&format!(
                "| RowAlpha_{i} | 9{i}% | Detailed benchmark evaluation row for the first half of the table |\n"
            ));
        }
        for i in 0..20 {
            dense_table.push_str(&format!(
                "| RowBeta_{i} | 8{i}% | Detailed benchmark evaluation row for the second half of the table |\n"
            ));
        }
        assert!(dense_table.len() > 1_500);

        let unit = ReadingUnit {
            heading: "4.1 Performance Comparison".into(),
            char_start: 0,
            char_end: dense_table.len(),
            text: dense_table,
            prev_context: None,
            doc_outline: None,
            source_language: Some("English".into()),
        };
        let ex = extract_unit(&TruncatingDenseLlm, &unit, &GraphContext::default(), 2000)
            .await
            .expect("auto-split must recover from max_tokens EOF truncation");

        let labels: Vec<&str> = ex.nodes.iter().map(|n| n.label.as_str()).collect();
        assert!(labels.contains(&"AlphaMetric"), "left half recovered: {labels:?}");
        assert!(labels.contains(&"BetaMetric"), "right half recovered: {labels:?}");
        assert_eq!(ex.edges.len(), 2);
    }

    #[test]
    fn sanitize_edge_props_and_scope_compatibility() {
        let raw = serde_json::json!({
            "Dataset": "MuSiQue",
            "metric": "R@5",
            "empty": "   ",
            "nested": {"bad": 1},
            "bad key!": "drop",
            "delta": 6.2
        });
        let clean = sanitize_edge_props(Some(&raw)).expect("valid props");
        assert_eq!(clean["dataset"], "MuSiQue");
        assert_eq!(clean["metric"], "R@5");
        assert_eq!(clean["delta"], 6.2);
        assert!(clean.get("empty").is_none());
        assert!(clean.get("nested").is_none());
        assert!(clean.get("bad key!").is_none());

        let p_locomo = serde_json::json!({"dataset": "LOCOMO", "metric": "F1"});
        let p_musique = serde_json::json!({"dataset": "MuSiQue", "metric": "R@5"});
        let p_musique_only = serde_json::json!({"dataset": "musique"});
        assert!(!edge_props_scope_compatible(Some(&p_locomo), Some(&p_musique)));
        assert!(edge_props_scope_compatible(Some(&p_musique), Some(&p_musique_only)));
        assert!(edge_props_scope_compatible(Some(&p_musique), None));
        assert_ne!(
            canonical_props_key(Some(&p_locomo)),
            canonical_props_key(Some(&p_musique))
        );
    }
}
