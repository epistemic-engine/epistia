//! Judge capability — the System One decision model (D5/D29).
//!
//! The judge scores typed questions against a shared state in one forward
//! pass; it never generates text (`usage.output_tokens` is always 0).
//! Judgement is separated from narration (D6).
//!
//! Every result carries a probability, a pattern-aware margin (D40) and a
//! gate flag (D36/D39): below-margin judgements are returned in full,
//! flagged, and left to the caller — the core takes no action.

pub mod budget;
pub mod caps;
pub mod fallback;
pub mod questions;
pub mod systemone;

pub use caps::JudgeCaps;
pub use fallback::{is_fallback_eligible, FallbackJudge, DEFAULT_FALLBACK_COOLDOWN_SECS};
pub use questions::{Question, Questions};
pub use systemone::SystemOneJudge;

use std::collections::BTreeMap;

use async_trait::async_trait;
use serde_json::Value;

use crate::error::Result;

/// Convenience constructor for calibrated decision models (System One's Jev, or open-weights
/// local alternatives such as Kev running on Ollama):
/// `judge::systemone(base_url, model, api_key)`.
pub fn systemone(
    base_url: impl Into<String>,
    model: impl Into<String>,
    api_key: Option<String>,
) -> SystemOneJudge {
    SystemOneJudge::new(base_url, model, api_key)
}

#[derive(Debug, Clone)]
pub struct ReasonOpts {
    /// Gate threshold (D36, default 0.20). Semantics per question type (D40):
    /// noul `|P − 0.5|`; choice `p_winner − p_runner_up`; score `confidence`.
    pub margin: f32,
    /// Override the client-side state budget (bytes). `None` = discovered
    /// ceiling minus margin (D31). Replay of archived decisions sets this to
    /// skip the pre-check: the state was accepted once already, and the
    /// provider enforces its own limit (a fresh conservative discovery must
    /// not block replaying history).
    pub state_budget_override: Option<usize>,
    /// Optional point-in-time ISO-8601 timestamp (`as_of`) for bi-temporal graph
    /// retrieval during reasoning (`None` = current active graph at `now`).
    pub as_of: Option<String>,
    /// Optional transaction/system-time ISO-8601 timestamp (`known_at`, Schema v10)
    /// reconstructing what the system knew at `known_at` (`tx_from <= known_at < tx_until`).
    pub known_at: Option<String>,
    /// Bounded concurrency for independent batched judge calls (e.g. P1 entailment groups).
    /// Default `1` (strictly sequential — safe for local single-GPU Ollama servers; raise to e.g. `4` for cloud judges).
    pub concurrency: usize,
    /// Optional minimum `judge_p` threshold for `tentative` (`proposed`) edges to
    /// participate in graph expansion & PPR during reasoning (e.g. `Some(0.50)`, or
    /// `Some(0.30)` during explicit low-confidence fallback). `None` lets `Epistia`
    /// apply the database's configured default (`include_tentative` / `min_tentative_p`).
    pub min_tentative_p: Option<f32>,
    /// Optional overlay layer filter during recall/expansion/PPR (`None` = all layers).
    pub layers: Option<Vec<String>>,
}

impl Default for ReasonOpts {
    fn default() -> Self {
        Self {
            margin: 0.20,
            state_budget_override: None,
            as_of: None,
            known_at: None,
            concurrency: 1,
            min_tentative_p: None,
            layers: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    /// margin >= ReasonOpts::margin
    Accepted,
    /// margin < ReasonOpts::margin — informational only; the full answer is
    /// still returned and the core takes no further action (D39).
    BelowMargin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QType {
    Noul,
    Choice,
    Score,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AnswerValue {
    Bool(bool),
    Choice(String),
    /// Mean level index (the model's `score` output).
    Score(f64),
}

#[derive(Debug, Clone)]
pub struct Answer {
    pub qtype: QType,
    pub value: AnswerValue,
    /// P(the returned answer holds). For noul this is the probability of the
    /// returned value — `1 − P(true)` when the answer is FALSE (v0.11 pin).
    pub probability: f32,
    /// Pattern-aware margin (D40), compared against `ReasonOpts::margin`.
    pub margin: f32,
    pub gate: Gate,
    /// The model's concentration measure — **not** accuracy (§8). For noul,
    /// which reports no confidence, this is `max(P, 1 − P)`.
    pub confidence: f32,
    /// Full distribution, so a caller can recompute any gate.
    pub probabilities: BTreeMap<String, f32>,
    /// Score only: level index → level label.
    pub legend: Option<BTreeMap<String, String>>,
}

#[derive(Debug, Clone, Default)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

#[derive(Debug, Clone)]
pub struct Judgement {
    pub model: String,
    pub answers: BTreeMap<String, Answer>,
    pub usage: Usage,
    /// sha256 of the serialized state — replay key (D8).
    pub state_sha256: String,
    pub raw_request: String,
    pub raw_response: String,
    /// Set by the facade after the decision is logged.
    pub decision_id: Option<String>,
    /// Wall-clock duration of the judge call in milliseconds.
    pub duration_ms: u64,
    /// True when the judge transparently retried a transient failure (e.g. MLX 500 OOM).
    pub retried: bool,
}

/// sha256 of the serialized state — the replay key used in `decision` (D8).
pub fn state_sha256(state: &Value) -> String {
    systemone::sha256_hex(&state.to_string())
}

#[async_trait]
pub trait Judge: Send + Sync {
    fn model(&self) -> &str;
    /// Discovered at first use, cached (D30) — never hardcoded.
    async fn caps(&self) -> Result<JudgeCaps>;
    /// Seed previously discovered capabilities (e.g. from `meta`) to skip
    /// startup probe calls. Default no-op for custom/mock judges.
    fn seed_caps(&self, _caps: JudgeCaps) {}
    async fn ask(&self, state: &Value, questions: &Questions, opts: &ReasonOpts) -> Result<Judgement>;
}
