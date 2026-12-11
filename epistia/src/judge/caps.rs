//! Discovered judge capabilities (D30) — never hardcoded.
//!
//! Measured facts that motivate this: two models on ONE server disagreed on
//! all three limits (`choice` 1–255 Kev vs 2–26 nimble; `score` ≤255 vs 2–10;
//! state ≥132 KiB vs 64 KiB). Discovery probes once at first use and caches.
//!
//! Probe discipline:
//! - every probe state carries a unique marker (D33, prefix-cache defeat)
//! - any error counts as rejection — never branch on a specific status code
//!   (observed 400/413/500 where docs said 422)
//! - the state ceiling is the last ACCEPTED doubling probe, capped at
//!   128 KiB: a 256 KiB probe is a ~32k-token prefill that takes minutes on
//!   the 16 GB host — discovery must stay cheap. 128 KiB still clears
//!   nimble's 64 KiB wall and matches Kev's measured ≥132 KiB tolerance.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use crate::error::Result;
use crate::judge::questions::Questions;
use crate::judge::systemone::SystemOneJudge;

pub const STATE_PROBE_CAP: usize = 128 * 1024;
/// Empirical safe default on a 16 GB host with a ~9 GB judge (C3, Status §4).
/// Not probed: batch ceiling is memory-pressure dependent, not a fixed limit.
pub const DEFAULT_MAX_BATCH: u16 = 20;
/// Empirical per-request question-count limit measured on Kev (arXiv experiment:
/// HTTP 400 "questions must contain 1–64 fields"). Also probed during discovery.
pub const DEFAULT_MAX_QUESTIONS: u16 = 64;

fn default_max_questions() -> u16 {
    DEFAULT_MAX_QUESTIONS
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JudgeCaps {
    pub max_choice: u16,
    pub min_choice: u16,
    pub max_score: u16,
    pub min_score: u16,
    /// Last accepted state size in bytes (serialized state + questions must
    /// fit under this; see budget.rs).
    pub max_state_bytes: usize,
    pub max_batch: u16,
    /// Maximum number of questions accepted in a single `/v1/systemone` request.
    #[serde(default = "default_max_questions")]
    pub max_questions: u16,
}

fn probe_state(marker: &str) -> Value {
    Value::String(format!(
        "caps-probe {marker}: Mimir provides PostgreSQL. Answer from this state only."
    ))
}

fn padded_state(bytes: usize) -> Value {
    let marker = Uuid::now_v7().to_string();
    let head = format!("state-size probe {marker}. ");
    let filler = "The quick brown fox jumps over the lazy dog. ";
    let mut s = head;
    while s.len() < bytes {
        s.push_str(filler);
    }
    s.truncate(bytes);
    Value::String(s)
}

async fn choice_accepted(j: &SystemOneJudge, n: usize) -> bool {
    let opts: Vec<(String, Option<String>)> = (0..n)
        .map(|i| (format!("o{i}"), Some(format!("candidate {i}"))))
        .collect();
    let q = Questions::new().choice_dyn("probe", "Pick any option.", opts);
    j.ask_raw(&probe_state("choice"), &q).await.is_ok()
}

async fn score_accepted(j: &SystemOneJudge, n: usize) -> bool {
    let levels: Vec<String> = (0..n).map(|i| format!("level {i}")).collect();
    let refs: Vec<&str> = levels.iter().map(|s| s.as_str()).collect();
    let q = Questions::new().score("probe", "Grade the statement.", &refs);
    j.ask_raw(&probe_state("score"), &q).await.is_ok()
}

async fn state_accepted(j: &SystemOneJudge, bytes: usize) -> bool {
    let q = Questions::new().noul("probe", "Does Mimir provide PostgreSQL?");
    j.ask_raw(&padded_state(bytes), &q).await.is_ok()
}

async fn questions_accepted(j: &SystemOneJudge, n: usize) -> bool {
    let mut q = Questions::new();
    for i in 0..n {
        q = q.noul(format!("p{i}"), "Does Mimir provide PostgreSQL?");
    }
    j.ask_raw(&probe_state("questions"), &q).await.is_ok()
}

/// Largest accepted n in [lo, hi], assuming acceptance is monotone.
async fn binary_max<F, Fut>(lo: usize, hi: usize, mut probe: F) -> usize
where
    F: FnMut(usize) -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    let (mut lo, mut hi) = (lo, hi);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if probe(mid).await {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

pub async fn discover(j: &SystemOneJudge) -> Result<JudgeCaps> {
    // Liveness check first: propagate transport/auth/5xx errors immediately so an
    // unreachable endpoint NEVER poisons `meta` with degenerate caps (max_choice=1)
    // and `FallbackJudge::caps()` can trip cleanly to the fallback provider.
    let liveness = Questions::new().noul("liveness", "Does Mimir provide PostgreSQL?");
    j.ask_raw(&probe_state("liveness"), &liveness).await?;

    // choice ceiling: published 255 is the starting hint, not an assumption
    let max_choice = if choice_accepted(j, 255).await {
        if choice_accepted(j, 256).await {
            // unknown backend with a higher ceiling — expand, then search
            let mut hi = 512;
            while hi <= 1024 && choice_accepted(j, hi).await {
                hi *= 2;
            }
            binary_max(256, hi.min(1024), |n| choice_accepted(j, n)).await as u16
        } else {
            255
        }
    } else {
        binary_max(1, 254, |n| choice_accepted(j, n)).await as u16
    };
    let min_choice = if choice_accepted(j, 1).await { 1 } else { 2 };

    let max_score = if score_accepted(j, 255).await {
        if score_accepted(j, 256).await {
            let mut hi = 512;
            while hi <= 1024 && score_accepted(j, hi).await {
                hi *= 2;
            }
            binary_max(256, hi.min(1024), |n| score_accepted(j, n)).await as u16
        } else {
            255
        }
    } else {
        binary_max(1, 254, |n| score_accepted(j, n)).await as u16
    };
    let min_score = if score_accepted(j, 1).await { 1 } else { 2 };

    // state ceiling: double from 64 KiB until rejection or the probe cap.
    // One retry per size: a single failed probe (memory contention, C3) must
    // not collapse the discovered ceiling to the fallback.
    let mut last_accepted = 0usize;
    let mut size = 64 * 1024;
    while size <= STATE_PROBE_CAP {
        if state_accepted(j, size).await || state_accepted(j, size).await {
            last_accepted = size;
            size *= 2;
        } else {
            break;
        }
    }
    if last_accepted == 0 {
        // even 64 KiB failed — fall back to a small safe budget
        last_accepted = 16 * 1024;
    }

    // per-request question ceiling: Kev accepts 1–64 (measured on arXiv)
    let max_questions = if questions_accepted(j, DEFAULT_MAX_QUESTIONS as usize).await {
        DEFAULT_MAX_QUESTIONS
    } else {
        binary_max(1, (DEFAULT_MAX_QUESTIONS as usize).saturating_sub(1), |n| {
            questions_accepted(j, n)
        })
        .await as u16
    };

    Ok(JudgeCaps {
        max_choice,
        min_choice,
        max_score,
        min_score,
        max_state_bytes: last_accepted,
        max_batch: DEFAULT_MAX_BATCH,
        max_questions,
    })
}

/// Request body for a raw ask (Appendix A).
pub(crate) fn request_body(model: &str, state: &Value, questions: &Questions) -> Value {
    json!({ "model": model, "state": state, "questions": questions.to_json() })
}
