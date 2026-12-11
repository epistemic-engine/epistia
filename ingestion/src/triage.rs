//! Optional 3-Tier Epistemic Triage (`epistia-ingest::triage`).
//!
//! Classifies source nodes (e.g., articles, document sections, or structured dataset roots in
//! `layer = "base"`) against a caller-supplied `scope_context` using Epistia's calibrated
//! decision-model Judge — while keeping **eager** workflows first-class and 100% optional:
//!
//! - [`TriageMode::Eager`]: bypasses the Judge completely and marks all eligible nodes
//!   [`TriageTier::Eager`] (`triage_source = "deterministic"`), allowing applications to switch
//!   between eager and lazy execution with a single enum value.
//! - [`TriageMode::Lazy`] (3-tier epistemic gate):
//!   - `Gate::BelowMargin` (either `true` or `false` inside the uncertainty band) → [`TriageTier::Deferred`]
//!     (stays searchable in `base` at 0 LLM cost until demanded).
//!   - `Gate::Accepted` + `Bool(true)` → [`TriageTier::Eager`] (materialize immediately).
//!   - `Gate::Accepted` + `Bool(false)` → [`TriageTier::OutOfScope`] (parked in `base` with `p` + reason).
//! - [`TriageMode::Conservative`]: only `Gate::Accepted` + `Bool(false)` → [`TriageTier::OutOfScope`];
//!   both `Bool(true)` and `Gate::BelowMargin` → [`TriageTier::Eager`].
//!
//! All triage metadata is persisted strictly inside `node.props` via [`NodeUpdate::merge_props`]
//! (0 embedder calls, 0 FTS5 writes). Manual and on-demand promotions (`triage_source = "manual"`
//! or `"on_demand"`) are preserved across subsequent automatic triage runs unless
//! `opts.override_manual == true`.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use epistia::{AnswerValue, Epistia, Gate, Node, NodeUpdate, Questions, ReasonOpts};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// Classification tier assigned to a source node during epistemic triage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriageTier {
    /// Confirmed relevant (or explicitly eager) — materialize into target overlay layer immediately.
    Eager,
    /// Borderline / uncertain (`Gate::BelowMargin`) — keep searchable in `base` at 0 LLM cost until needed.
    Deferred,
    /// Confirmed irrelevant (`Gate::Accepted` + `Bool(false)`) — parked in `base` with probability and reason.
    OutOfScope,
}

impl TriageTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            TriageTier::Eager => "eager",
            TriageTier::Deferred => "deferred",
            TriageTier::OutOfScope => "out_of_scope",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "eager" => Some(TriageTier::Eager),
            "deferred" => Some(TriageTier::Deferred),
            "out_of_scope" | "out-of-scope" => Some(TriageTier::OutOfScope),
            _ => None,
        }
    }

    /// Default `materialization_state` for a node that has not been materialized yet.
    pub fn pending_state_str(&self) -> &'static str {
        match self {
            TriageTier::Eager => "pending",
            TriageTier::Deferred => "deferred",
            TriageTier::OutOfScope => "out_of_scope",
        }
    }
}

/// Triage execution mode controlling how eager vs. lazy classification behaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TriageMode {
    /// Strict 3-tier lazy mode:
    /// `BelowMargin => Deferred`, `True+Accepted => Eager`, `False+Accepted => OutOfScope`.
    #[default]
    Lazy,
    /// Conservative mode (eager on uncertainty):
    /// Only `False+Accepted => OutOfScope`; both `True` and `BelowMargin` => `Eager`.
    Conservative,
    /// Full eager mode (0 Judge calls):
    /// Marks all eligible nodes as `Eager` (`triage_source = "deterministic"`).
    Eager,
}

/// Options for [`triage_nodes`] and [`triage_nodes_with_progress`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriageOpts {
    /// Free-text description of current goal / scope (e.g. project brief, scope_in, scope_out).
    pub scope_context: String,
    /// Optional custom relevance question template (supports `{key}`, `{label}`, `{kind}`).
    #[serde(default)]
    pub question_template: Option<String>,
    /// Triage mode (`Lazy`, `Conservative`, or `Eager`). Default: `TriageMode::Lazy`.
    #[serde(default)]
    pub mode: TriageMode,
    /// Max candidates per Judge batch (bounded further by `judge.caps()`). Default: `6`.
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    /// Max UTF-8 characters of each node's `body` sent in Judge state. Default: `900`.
    #[serde(default = "default_max_excerpt_chars")]
    pub max_excerpt_chars: usize,
    /// Optional decision margin override (default: `client.default_margin()`).
    #[serde(default)]
    pub margin: Option<f32>,
    /// Skip nodes already triaged with matching `triage_scope_hash` + `triage_content_hash`. Default: `true`.
    #[serde(default = "default_true")]
    pub skip_unchanged: bool,
    /// If `true`, re-triage even manually or on-demand promoted nodes. Default: `false`.
    #[serde(default)]
    pub override_manual: bool,
    /// Persist triage metadata into each node's `props` (0 embedder calls). Default: `true`.
    #[serde(default = "default_true")]
    pub persist_props: bool,
    /// Optional fallback tier when no Judge is configured (default: `TriageTier::Eager`).
    #[serde(default)]
    pub no_judge_tier: Option<TriageTier>,
}

fn default_batch_size() -> usize {
    6
}

fn default_max_excerpt_chars() -> usize {
    900
}

fn default_true() -> bool {
    true
}

impl Default for TriageOpts {
    fn default() -> Self {
        Self {
            scope_context: String::new(),
            question_template: None,
            mode: TriageMode::Lazy,
            batch_size: default_batch_size(),
            max_excerpt_chars: default_max_excerpt_chars(),
            margin: None,
            skip_unchanged: true,
            override_manual: false,
            persist_props: true,
            no_judge_tier: None,
        }
    }
}

/// Progress update emitted after each triage batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriageProgress {
    pub batch_index: usize,
    pub batches_total: usize,
    pub processed: usize,
    pub total: usize,
    pub eager: usize,
    pub deferred: usize,
    pub out_of_scope: usize,
}

/// Per-node triage verdict returned inside [`TriageReport`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeTriageDecision {
    pub node_id: String,
    pub label: String,
    pub tier: TriageTier,
    pub probability: Option<f32>,
    /// `"accepted" | "below_margin" | "cached" | "manual_preserved" | "eager" | "fallback"`
    pub gate: String,
    pub reason: String,
    pub cached: bool,
}

/// Aggregate result of [`triage_nodes`] / [`triage_nodes_with_progress`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TriageReport {
    pub eager_ids: Vec<String>,
    pub deferred_ids: Vec<String>,
    pub out_of_scope_ids: Vec<String>,
    pub skipped_cached: usize,
    pub skipped_manual: usize,
    pub decisions: Vec<NodeTriageDecision>,
    pub scope_hash: String,
    pub elapsed_ms: u64,
}

/// Deterministic SHA-256 content hash of a source node's `(label, body)`.
pub fn node_content_hash(label: &str, body: &str) -> String {
    let mut h = Sha256::new();
    h.update(label.as_bytes());
    h.update(b"\n");
    h.update(body.as_bytes());
    format!("sha256:{:x}", h.finalize())
}

/// Deterministic SHA-256 hash of a `scope_context` (trimmed) + triage mode.
pub fn scope_context_hash(scope_context: &str) -> String {
    let mut h = Sha256::new();
    h.update(scope_context.trim().as_bytes());
    format!("sha256:{:x}", h.finalize())
}

fn round_p(p: f32) -> f64 {
    ((p as f64) * 10_000.0).round() / 10_000.0
}

fn clip_utf8(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut out = String::new();
    for (count, ch) in s.chars().enumerate() {
        if count >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

fn prop_str<'a>(props: &'a Option<Value>, key: &str) -> Option<&'a str> {
    props
        .as_ref()
        .and_then(|p| p.get(key))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn prop_f32(props: &Option<Value>, key: &str) -> Option<f32> {
    props
        .as_ref()
        .and_then(|p| p.get(key))
        .and_then(Value::as_f64)
        .map(|v| v as f32)
}

fn build_triage_props_patch(
    existing_props: &Option<Value>,
    tier: TriageTier,
    source: &str,
    probability: Option<f32>,
    reason: &str,
    scope_hash: Option<&str>,
    content_hash: Option<&str>,
) -> Value {
    let already_materialized = prop_str(existing_props, "materialization_state") == Some("materialized");
    let mat_state = if already_materialized && tier == TriageTier::Eager {
        "materialized"
    } else if already_materialized && tier != TriageTier::Eager {
        // Keep `materialized` if already extracted unless caller explicitly demotes via promote_nodes
        // or re-triages out of scope; report the new triage_tier honestly alongside.
        tier.pending_state_str()
    } else {
        tier.pending_state_str()
    };

    let mut map = serde_json::Map::new();
    map.insert("materialization_state".into(), json!(mat_state));
    map.insert("triage_tier".into(), json!(tier.as_str()));
    map.insert("triage_source".into(), json!(source));
    if let Some(p) = probability {
        map.insert("triage_p".into(), json!(round_p(p)));
    }
    map.insert("triage_reason".into(), json!(reason));
    if let Some(sh) = scope_hash {
        map.insert("triage_scope_hash".into(), json!(sh));
    }
    if let Some(ch) = content_hash {
        map.insert("triage_content_hash".into(), json!(ch));
    }
    Value::Object(map)
}

fn record_decision(report: &mut TriageReport, d: NodeTriageDecision) {
    match d.tier {
        TriageTier::Eager => report.eager_ids.push(d.node_id.clone()),
        TriageTier::Deferred => report.deferred_ids.push(d.node_id.clone()),
        TriageTier::OutOfScope => report.out_of_scope_ids.push(d.node_id.clone()),
    }
    report.decisions.push(d);
}

/// 0-LLM, 0-embedder helper to explicitly promote or reclassify nodes in `node.props`
/// (e.g. for 1-click UI overrides or agent on-demand `deepen` requests).
///
/// Setting `source = "manual"` or `"on_demand"` protects these nodes from being
/// downgraded by subsequent automatic [`triage_nodes`] runs (unless `override_manual: true`).
pub async fn promote_nodes(
    client: &Epistia,
    node_ids: &[String],
    tier: TriageTier,
    source: &str,
    reason: Option<&str>,
) -> Result<usize, String> {
    if node_ids.is_empty() {
        return Ok(0);
    }
    let ns = client.namespace().to_string();
    let mut seen: HashSet<&str> = HashSet::new();
    let unique_ids: Vec<String> = node_ids
        .iter()
        .filter(|id| seen.insert(id.as_str()))
        .cloned()
        .collect();
    let loaded = client
        .store()
        .nodes_by_ids(&ns, &unique_ids)
        .await
        .map_err(|e| e.to_string())?;
    let by_id: HashMap<String, Node> = loaded
        .into_iter()
        .filter_map(|n| n.id.clone().map(|id| (id, n)))
        .collect();

    let src = if source.trim().is_empty() {
        "manual"
    } else {
        source.trim()
    };
    let why = reason
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("Promoted to '{}' via {src}", tier.as_str()));

    let mut updated = 0usize;
    for id in &unique_ids {
        let Some(node) = by_id.get(id) else {
            continue;
        };
        let content_hash = node_content_hash(&node.label, &node.body);
        let already_mat = prop_str(&node.props, "materialization_state") == Some("materialized");
        let mat_state = if already_mat && tier == TriageTier::Eager {
            "materialized"
        } else {
            tier.pending_state_str()
        };
        let patch = json!({
            "materialization_state": mat_state,
            "triage_tier": tier.as_str(),
            "triage_source": src,
            "triage_reason": why,
            "triage_content_hash": content_hash,
        });
        client
            .update_node(id, NodeUpdate::merge_props(patch))
            .await
            .map_err(|e| e.to_string())?;
        updated += 1;
    }
    Ok(updated)
}

/// Classify a set of source nodes into [`TriageTier::Eager`], [`TriageTier::Deferred`], or
/// [`TriageTier::OutOfScope`] without progress callbacks.
pub async fn triage_nodes(
    client: &Epistia,
    node_ids: &[String],
    opts: &TriageOpts,
) -> Result<TriageReport, String> {
    triage_nodes_with_progress(client, node_ids, opts, |_| {}).await
}

/// Classify a set of source nodes with per-batch progress callbacks.
///
/// Honors manual/on-demand promotions (`triage_source == "manual" | "on_demand"` unless
/// `opts.override_manual == true`), skips unchanged cached decisions (`opts.skip_unchanged`),
/// respects `judge.caps()` (`max_questions` and `max_state_bytes`), and degrades gracefully
/// when no Judge is configured or a Judge batch errors.
pub async fn triage_nodes_with_progress<F>(
    client: &Epistia,
    node_ids: &[String],
    opts: &TriageOpts,
    on_progress: F,
) -> Result<TriageReport, String>
where
    F: Fn(TriageProgress) + Send + Sync,
{
    let t0 = Instant::now();
    let ns = client.namespace().to_string();
    let scope_hash = scope_context_hash(&opts.scope_context);
    let mut report = TriageReport {
        scope_hash: scope_hash.clone(),
        ..Default::default()
    };

    if node_ids.is_empty() {
        report.elapsed_ms = t0.elapsed().as_millis() as u64;
        return Ok(report);
    }

    let mut seen: HashSet<&str> = HashSet::new();
    let unique_ids: Vec<String> = node_ids
        .iter()
        .filter(|id| seen.insert(id.as_str()))
        .cloned()
        .collect();

    let loaded = client
        .store()
        .nodes_by_ids(&ns, &unique_ids)
        .await
        .map_err(|e| e.to_string())?;
    let by_id: HashMap<String, Node> = loaded
        .into_iter()
        .filter_map(|n| n.id.clone().map(|id| (id, n)))
        .collect();

    let mut pending: Vec<(String, Node, String)> = Vec::new();
    for id in &unique_ids {
        let Some(node) = by_id.get(id) else {
            continue;
        };
        let content_hash = node_content_hash(&node.label, &node.body);

        // 1. Preserve manual / on-demand promotions unless override_manual is set.
        let prev_source = prop_str(&node.props, "triage_source");
        if !opts.override_manual && matches!(prev_source, Some("manual") | Some("on_demand")) {
            let existing_tier = prop_str(&node.props, "triage_tier")
                .and_then(TriageTier::from_str_opt)
                .unwrap_or(TriageTier::Eager);
            let prev_p = prop_f32(&node.props, "triage_p");
            let prev_reason = prop_str(&node.props, "triage_reason")
                .map(str::to_string)
                .unwrap_or_else(|| {
                    format!(
                        "Preserved {} promotion ({})",
                        prev_source.unwrap_or("manual"),
                        existing_tier.as_str()
                    )
                });
            report.skipped_manual += 1;
            record_decision(
                &mut report,
                NodeTriageDecision {
                    node_id: id.clone(),
                    label: node.label.clone(),
                    tier: existing_tier,
                    probability: prev_p,
                    gate: "manual_preserved".into(),
                    reason: prev_reason,
                    cached: true,
                },
            );
            continue;
        }

        // 2. Skip unchanged cached triage when scope_hash + content_hash match.
        if opts.skip_unchanged
            && prop_str(&node.props, "triage_scope_hash") == Some(scope_hash.as_str())
            && prop_str(&node.props, "triage_content_hash") == Some(content_hash.as_str())
        {
            if let Some(cached_tier) =
                prop_str(&node.props, "triage_tier").and_then(TriageTier::from_str_opt)
            {
                let prev_p = prop_f32(&node.props, "triage_p");
                let prev_reason = prop_str(&node.props, "triage_reason")
                    .map(str::to_string)
                    .unwrap_or_else(|| "Reused cached triage decision".into());
                report.skipped_cached += 1;
                record_decision(
                    &mut report,
                    NodeTriageDecision {
                        node_id: id.clone(),
                        label: node.label.clone(),
                        tier: cached_tier,
                        probability: prev_p,
                        gate: "cached".into(),
                        reason: prev_reason,
                        cached: true,
                    },
                );
                continue;
            }
        }

        pending.push((id.clone(), node.clone(), content_hash));
    }

    let total_nodes = report.decisions.len() + pending.len();
    if pending.is_empty() {
        report.elapsed_ms = t0.elapsed().as_millis() as u64;
        return Ok(report);
    }

    // Mode 1: Pure deterministic Eager mode (0 Judge calls).
    if opts.mode == TriageMode::Eager {
        for (id, node, content_hash) in pending {
            let reason = "Eager triage mode (0 Judge calls)".to_string();
            if opts.persist_props {
                let patch = build_triage_props_patch(
                    &node.props,
                    TriageTier::Eager,
                    "deterministic",
                    None,
                    &reason,
                    Some(&scope_hash),
                    Some(&content_hash),
                );
                client
                    .update_node(&id, NodeUpdate::merge_props(patch))
                    .await
                    .map_err(|e| e.to_string())?;
            }
            record_decision(
                &mut report,
                NodeTriageDecision {
                    node_id: id,
                    label: node.label,
                    tier: TriageTier::Eager,
                    probability: None,
                    gate: "eager".into(),
                    reason,
                    cached: false,
                },
            );
        }
        on_progress(TriageProgress {
            batch_index: 1,
            batches_total: 1,
            processed: report.decisions.len(),
            total: total_nodes,
            eager: report.eager_ids.len(),
            deferred: report.deferred_ids.len(),
            out_of_scope: report.out_of_scope_ids.len(),
        });
        report.elapsed_ms = t0.elapsed().as_millis() as u64;
        return Ok(report);
    }

    // Mode 2: Graceful degradation when no Judge is configured.
    let Some(judge) = client.judge_provider() else {
        let fallback_tier = opts.no_judge_tier.unwrap_or(TriageTier::Eager);
        let reason = format!(
            "No calibrated judge configured; defaulted to '{}'",
            fallback_tier.as_str()
        );
        for (id, node, content_hash) in pending {
            if opts.persist_props {
                let patch = build_triage_props_patch(
                    &node.props,
                    fallback_tier,
                    "deterministic",
                    None,
                    &reason,
                    Some(&scope_hash),
                    Some(&content_hash),
                );
                client
                    .update_node(&id, NodeUpdate::merge_props(patch))
                    .await
                    .map_err(|e| e.to_string())?;
            }
            record_decision(
                &mut report,
                NodeTriageDecision {
                    node_id: id,
                    label: node.label,
                    tier: fallback_tier,
                    probability: None,
                    gate: "fallback".into(),
                    reason: reason.clone(),
                    cached: false,
                },
            );
        }
        on_progress(TriageProgress {
            batch_index: 1,
            batches_total: 1,
            processed: report.decisions.len(),
            total: total_nodes,
            eager: report.eager_ids.len(),
            deferred: report.deferred_ids.len(),
            out_of_scope: report.out_of_scope_ids.len(),
        });
        report.elapsed_ms = t0.elapsed().as_millis() as u64;
        return Ok(report);
    };

    // Mode 3: Calibrated Judge 3-tier / conservative batched triage.
    let caps = judge.caps().await.ok();
    let max_q = caps
        .as_ref()
        .map(|c| c.max_questions as usize)
        .unwrap_or(16)
        .max(1);
    let max_bytes = caps
        .as_ref()
        .map(|c| c.max_state_bytes)
        .unwrap_or(28_000)
        .max(4_096);
    let target_batch = opts.batch_size.clamp(1, 32).min(max_q);
    let excerpt_cap = opts.max_excerpt_chars.clamp(100, 4_000);
    let scope_clipped = clip_utf8(opts.scope_context.trim(), (max_bytes / 3).min(4_000));
    let margin = opts
        .margin
        .unwrap_or_else(|| client.default_margin())
        .clamp(0.0, 0.5);

    // Dynamic chunking respecting both `target_batch` and `max_state_bytes`.
    let mut batches: Vec<Vec<(String, Node, String)>> = Vec::new();
    let mut current: Vec<(String, Node, String)> = Vec::new();
    let mut current_bytes = scope_clipped.len() + 256;
    for item in pending {
        let est_bytes = item.1.label.len() + item.1.body.len().min(excerpt_cap * 4) + 180;
        if !current.is_empty()
            && (current.len() >= target_batch || current_bytes + est_bytes > max_bytes - 512)
        {
            batches.push(std::mem::take(&mut current));
            current_bytes = scope_clipped.len() + 256;
        }
        current_bytes += est_bytes;
        current.push(item);
    }
    if !current.is_empty() {
        batches.push(current);
    }

    let batches_total = batches.len();
    let reason_opts = ReasonOpts {
        margin,
        ..Default::default()
    };

    for (batch_idx, batch) in batches.into_iter().enumerate() {
        let mut items_json: Vec<Value> = Vec::with_capacity(batch.len());
        let mut qs = Questions::new();
        for (i, (_id, node, _hash)) in batch.iter().enumerate() {
            let key = format!("item_{}", i + 1);
            items_json.push(json!({
                "key": key,
                "label": node.label,
                "kind": node.kind,
                "layer": node.layer,
                "excerpt": clip_utf8(&node.body, excerpt_cap),
            }));
            let q_text = match opts.question_template.as_deref() {
                Some(tmpl) if !tmpl.trim().is_empty() => tmpl
                    .replace("{key}", &key)
                    .replace("{label}", &node.label)
                    .replace("{kind}", &node.kind),
                _ => format!(
                    "Is source item '{}' ({}) directly relevant to the scope_context?",
                    node.label, key
                ),
            };
            qs = qs.noul(key, q_text);
        }

        let state = json!({
            "scope_context": scope_clipped,
            "candidates": items_json,
        });

        let batch_res = epistia::reason::ask_logged(
            client.store(),
            judge.as_ref(),
            &ns,
            &state,
            &qs,
            &reason_opts,
        )
        .await;

        match batch_res {
            Ok(jud) => {
                for (i, (id, node, content_hash)) in batch.into_iter().enumerate() {
                    let key = format!("item_{}", i + 1);
                    let (tier, prob, gate_str, reason) = match jud.answers.get(&key) {
                        Some(ans) => {
                            let p_true = ans
                                .probabilities
                                .get("true")
                                .copied()
                                .unwrap_or(match ans.value {
                                    AnswerValue::Bool(true) => ans.probability,
                                    AnswerValue::Bool(false) => 1.0 - ans.probability,
                                    _ => 0.5,
                                });
                            match ans.gate {
                                Gate::BelowMargin => {
                                    let t = match opts.mode {
                                        TriageMode::Lazy => TriageTier::Deferred,
                                        TriageMode::Conservative | TriageMode::Eager => {
                                            TriageTier::Eager
                                        }
                                    };
                                    let why = format!(
                                        "Borderline relevance (p_true={p_true:.2}, margin={:.2} < {margin:.2}); {}",
                                        ans.margin,
                                        if t == TriageTier::Deferred {
                                            "deferred in base for on-demand materialization"
                                        } else {
                                            "promoted eagerly (conservative mode)"
                                        }
                                    );
                                    (t, Some(p_true), "below_margin".to_string(), why)
                                }
                                Gate::Accepted => match ans.value {
                                    AnswerValue::Bool(true) => (
                                        TriageTier::Eager,
                                        Some(p_true),
                                        "accepted".to_string(),
                                        format!(
                                            "Confirmed relevant to scope (p_true={p_true:.2}, margin={:.2})",
                                            ans.margin
                                        ),
                                    ),
                                    AnswerValue::Bool(false) => (
                                        TriageTier::OutOfScope,
                                        Some(p_true),
                                        "accepted".to_string(),
                                        format!(
                                            "Confirmed out of scope (p_true={p_true:.2}, margin={:.2})",
                                            ans.margin
                                        ),
                                    ),
                                    _ => (
                                        TriageTier::Deferred,
                                        Some(p_true),
                                        "below_margin".to_string(),
                                        "Unexpected non-boolean judge answer; deferred".to_string(),
                                    ),
                                },
                            }
                        }
                        None => {
                            let t = match opts.mode {
                                TriageMode::Lazy => TriageTier::Deferred,
                                TriageMode::Conservative | TriageMode::Eager => TriageTier::Eager,
                            };
                            (
                                t,
                                None,
                                "fallback".to_string(),
                                "Missing judge answer for candidate; safe fallback".to_string(),
                            )
                        }
                    };

                    if opts.persist_props {
                        let patch = build_triage_props_patch(
                            &node.props,
                            tier,
                            "jev",
                            prob,
                            &reason,
                            Some(&scope_hash),
                            Some(&content_hash),
                        );
                        client
                            .update_node(&id, NodeUpdate::merge_props(patch))
                            .await
                            .map_err(|e| e.to_string())?;
                    }
                    record_decision(
                        &mut report,
                        NodeTriageDecision {
                            node_id: id,
                            label: node.label,
                            tier,
                            probability: prob,
                            gate: gate_str,
                            reason,
                            cached: false,
                        },
                    );
                }
            }
            Err(err) => {
                // Safe non-fatal fallback on Judge batch timeout / rate limit.
                let fallback_tier = match opts.mode {
                    TriageMode::Lazy => TriageTier::Deferred,
                    TriageMode::Conservative | TriageMode::Eager => TriageTier::Eager,
                };
                let reason = format!(
                    "Judge batch failed ({err}); safely marked '{}' for retry/on-demand",
                    fallback_tier.as_str()
                );
                for (id, node, content_hash) in batch {
                    if opts.persist_props {
                        let patch = build_triage_props_patch(
                            &node.props,
                            fallback_tier,
                            "deterministic",
                            None,
                            &reason,
                            Some(&scope_hash),
                            Some(&content_hash),
                        );
                        client
                            .update_node(&id, NodeUpdate::merge_props(patch))
                            .await
                            .map_err(|e| e.to_string())?;
                    }
                    record_decision(
                        &mut report,
                        NodeTriageDecision {
                            node_id: id,
                            label: node.label,
                            tier: fallback_tier,
                            probability: None,
                            gate: "fallback".into(),
                            reason: reason.clone(),
                            cached: false,
                        },
                    );
                }
            }
        }

        on_progress(TriageProgress {
            batch_index: batch_idx + 1,
            batches_total,
            processed: report.decisions.len(),
            total: total_nodes,
            eager: report.eager_ids.len(),
            deferred: report.deferred_ids.len(),
            out_of_scope: report.out_of_scope_ids.len(),
        });
    }

    report.elapsed_ms = t0.elapsed().as_millis() as u64;
    Ok(report)
}
