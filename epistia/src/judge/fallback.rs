//! Automatic fallback judge wrapper with a timed circuit-breaker (TODO #6).
//!
//! Wraps a primary `Judge` (e.g. cloud OpenRouter Jev 1.14) and a fallback `Judge`
//! (e.g. local Ollama Kev 9B). Falls back ONLY on transport/availability errors
//! (connection refused, DNS, timeout, HTTP 401/403/408/429/5xx) — NEVER on logical
//! or semantic errors (`StateTooLarge`, `QuantifiedClaim`, `TooManyOptions`, HTTP 400/422).
//!
//! When primary trips, a short cooldown (default 60s) routes subsequent calls straight
//! to fallback without paying repeated timeout delays, then probes primary again once
//! the cooldown expires. Every `Judgement` retains the actual answering leg's `model`,
//! so `decision.model` in SQLite is always honest.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::Value;

use crate::error::{Error, Result};
use crate::judge::{Judge, JudgeCaps, Judgement, Questions, ReasonOpts};

pub const DEFAULT_FALLBACK_COOLDOWN_SECS: u64 = 60;

/// Returns `true` ONLY for provider availability/transport/auth/rate-limit errors
/// where switching to a fallback provider is safe and meaningful.
/// Never returns `true` for semantic/budget/request-shape errors.
pub fn is_fallback_eligible(err: &Error) -> bool {
    match err {
        Error::Http(_) => true,
        Error::Judge { status, .. } => {
            *status == 401 || *status == 403 || *status == 408 || *status == 429 || *status >= 500
        }
        Error::Config(_) => true,
        Error::StateTooLarge { .. }
        | Error::TooManyOptions { .. }
        | Error::TooFewOptions { .. }
        | Error::TooManyQuestions { .. }
        | Error::NoCandidates
        | Error::QuantifiedClaim { .. }
        | Error::EmbedderMismatch { .. }
        | Error::NoEmbedder
        | Error::NoJudge
        | Error::Sqlite(_)
        | Error::Io(_)
        | Error::Embed(_)
        | Error::Join(_)
        | Error::Schema(_)
        | Error::Other(_) => false,
        #[cfg(feature = "postgres")]
        Error::Postgres(_) => false,
    }
}

pub struct FallbackJudge {
    primary: Arc<dyn Judge>,
    fallback: Arc<dyn Judge>,
    cooldown: Duration,
    tripped_at: Mutex<Option<Instant>>,
}

impl FallbackJudge {
    pub fn new(primary: Arc<dyn Judge>, fallback: Arc<dyn Judge>, cooldown: Duration) -> Self {
        Self {
            primary,
            fallback,
            cooldown,
            tripped_at: Mutex::new(None),
        }
    }

    pub fn primary(&self) -> &Arc<dyn Judge> {
        &self.primary
    }

    pub fn fallback(&self) -> &Arc<dyn Judge> {
        &self.fallback
    }

    pub fn is_tripped(&self) -> bool {
        let mut guard = self.tripped_at.lock().expect("fallback mutex");
        match *guard {
            Some(ts) if ts.elapsed() < self.cooldown => true,
            Some(_) => {
                *guard = None;
                false
            }
            None => false,
        }
    }

    fn trip(&self, err: &Error) {
        let mut guard = self.tripped_at.lock().expect("fallback mutex");
        let already = guard.is_some_and(|ts| ts.elapsed() < self.cooldown);
        *guard = Some(Instant::now());
        if !already {
            eprintln!(
                "epistia: primary judge '{}' unavailable ({err}); falling back to '{}' for {}s",
                self.primary.model(),
                self.fallback.model(),
                self.cooldown.as_secs()
            );
        }
    }
}

#[async_trait]
impl Judge for FallbackJudge {
    fn model(&self) -> &str {
        if self.is_tripped() {
            self.fallback.model()
        } else {
            self.primary.model()
        }
    }

    async fn caps(&self) -> Result<JudgeCaps> {
        if self.is_tripped() {
            return self.fallback.caps().await;
        }
        match self.primary.caps().await {
            Ok(c) => Ok(c),
            Err(e) if is_fallback_eligible(&e) => {
                self.trip(&e);
                self.fallback.caps().await
            }
            Err(e) => Err(e),
        }
    }

    fn seed_caps(&self, caps: JudgeCaps) {
        if self.is_tripped() {
            self.fallback.seed_caps(caps);
        } else {
            self.primary.seed_caps(caps);
        }
    }

    async fn ask(
        &self,
        state: &Value,
        questions: &Questions,
        opts: &ReasonOpts,
    ) -> Result<Judgement> {
        if self.is_tripped() {
            return self.fallback.ask(state, questions, opts).await;
        }
        match self.primary.ask(state, questions, opts).await {
            Ok(j) => Ok(j),
            Err(e) if is_fallback_eligible(&e) => {
                self.trip(&e);
                self.fallback.ask(state, questions, opts).await
            }
            Err(e) => Err(e),
        }
    }
}
