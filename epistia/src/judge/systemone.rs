//! The one System One client (D29): Ollama ≥ 0.40.4, llama.cpp server, hosted
//! Jev — the difference is a base URL, a model name, and optionally a key.
//!
//! Error discipline (Appendix A): published docs say 422; measured 400/413/500.
//! ALL 4xx/5xx map onto `Error::Judge { status, message }` — nothing branches
//! on a specific code.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::sync::OnceCell;

use crate::error::{Error, Result};
use crate::judge::caps::{self, JudgeCaps};
use crate::judge::questions::Questions;
use crate::judge::{budget, Answer, AnswerValue, Gate, Judge, Judgement, QType, ReasonOpts, Usage};

#[derive(Clone)]
pub struct SystemOneJudge {
    client: reqwest::Client,
    base_url: String,
    model: String,
    api_key: Option<String>,
    /// True for Google's Gemini Decisions API (`generativelanguage.googleapis.com/v1beta/decisions`):
    /// uses `x-goog-api-key`, `"input"` (serialized state string), and `to_gemini_json()`.
    gemini_mode: bool,
    /// Shared across clones: discovery runs once per model, not per handle.
    caps: Arc<OnceCell<JudgeCaps>>,
}

impl SystemOneJudge {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>, api_key: Option<String>) -> Self {
        let base_url = base_url.into().trim_end_matches('/').to_string();
        let gemini_mode = base_url
            .to_ascii_lowercase()
            .contains("generativelanguage.googleapis.com");
        Self {
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(180))
                .build()
                .expect("reqwest client"),
            base_url,
            model: model.into(),
            api_key,
            gemini_mode,
            caps: Arc::new(OnceCell::new()),
        }
    }

    /// Explicitly enable/disable Google Gemini Decisions API wire format (`gemini-decision-1`).
    pub fn with_gemini_mode(mut self, enabled: bool) -> Self {
        self.gemini_mode = enabled;
        self
    }

    /// Override the per-request timeout (default 180 s; discovery probes
    /// can be slow, ordinary questions are not).
    pub fn with_timeout(mut self, timeout: std::time::Duration) -> Self {
        self.client = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .expect("reqwest client");
        self
    }

    /// Resolve the POST endpoint URL from `base_url`:
    /// - Google Gemini Decisions mode: `.../v1beta/decisions`
    /// - Full System One / OpenRouter Decisions paths (`.../v1/systemone`, `.../decisions`, `.../decide`) verbatim
    /// - Bare host URLs (e.g. local Ollama `http://127.0.0.1:11434`): appends `/v1/systemone`.
    fn endpoint_url(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        if self.gemini_mode {
            if base.ends_with("/decisions") {
                base.to_string()
            } else if base.ends_with("/v1beta") {
                format!("{base}/decisions")
            } else {
                format!("{base}/v1beta/decisions")
            }
        } else if base.ends_with("/v1/systemone")
            || base.ends_with("/decisions")
            || base.ends_with("/decide")
        {
            base.to_string()
        } else {
            format!("{base}/v1/systemone")
        }
    }

    /// One raw request/response round-trip. Used by `ask` and by capability
    /// discovery (which must bypass the budget check — caps are unknown).
    pub async fn ask_raw(&self, state: &Value, questions: &Questions) -> Result<(Value, String, String)> {
        let state_str = serde_json::to_string(state).unwrap_or_default();
        let state_sha256 = sha256_hex(&state_str);
        let (body, gemini_id_map) = if self.gemini_mode {
            let (q_json, id_map) = questions.to_gemini_json_mapped();
            (
                serde_json::json!({
                    "model": self.model,
                    "input": state_str,
                    "questions": q_json,
                }),
                Some(id_map),
            )
        } else {
            (caps::request_body(&self.model, state, questions), None)
        };
        let request = body.to_string();
        let mut req = self.client.post(self.endpoint_url()).json(&body);
        if let Some(key) = &self.api_key {
            if self.gemini_mode {
                req = req.header("x-goog-api-key", key);
            } else {
                req = req.bearer_auth(key);
            }
        }
        let resp = req.send().await?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            let message = serde_json::from_str::<Value>(&text)
                .ok()
                .and_then(|v| {
                    v.get("error").and_then(|e| {
                        e.as_str()
                            .map(String::from)
                            .or_else(|| e.get("message").and_then(|m| m.as_str()).map(String::from))
                    })
                })
                .unwrap_or(text);
            return Err(Error::Judge { status: status.as_u16(), message });
        }
        let mut response: Value = serde_json::from_str(&text)
            .map_err(|e| Error::Judge { status: status.as_u16(), message: format!("unparseable response: {e}") })?;
        if let Some(id_map) = gemini_id_map {
            id_map.remap_response(&mut response);
        }
        Ok((response, request, state_sha256))
    }
}

#[derive(Debug, Deserialize)]
struct RawAnswer {
    #[serde(rename = "type")]
    qtype: String,
    noul: Option<f64>,
    choice: Option<String>,
    score: Option<f64>,
    probabilities: Option<BTreeMap<String, f64>>,
    confidence: Option<f64>,
    legend: Option<BTreeMap<String, String>>,
}

#[derive(Debug, Deserialize)]
struct RawUsage {
    #[serde(default, alias = "total_input_tokens")]
    input_tokens: u64,
    #[serde(default, alias = "total_output_tokens")]
    output_tokens: u64,
}

fn gate(margin: f32, threshold: f32) -> Gate {
    // Allow tiny IEEE-754 f32 representation slack (e.g. 0.7_f32 - 0.5_f32 == 0.19999999_f32 < 0.2_f32).
    if margin + 1e-6 >= threshold {
        Gate::Accepted
    } else {
        Gate::BelowMargin
    }
}

fn parse_answer(id: &str, raw: RawAnswer, threshold: f32) -> Result<Answer> {
    match raw.qtype.as_str() {
        "noul" => {
            let p = raw.noul.ok_or_else(|| Error::Judge {
                status: 0,
                message: format!("answer {id}: noul field missing"),
            })? as f32;
            let value = p > 0.5;
            // P(the returned answer holds) — v0.11 pin: 1 − P(true) for FALSE
            let probability = if value { p } else { 1.0 - p };
            let margin = (p - 0.5).abs();
            let mut probabilities = BTreeMap::new();
            probabilities.insert("true".to_string(), p);
            probabilities.insert("false".to_string(), 1.0 - p);
            Ok(Answer {
                qtype: QType::Noul,
                value: AnswerValue::Bool(value),
                probability,
                margin,
                gate: gate(margin, threshold),
                confidence: p.max(1.0 - p), // noul reports no confidence
                probabilities,
                legend: None,
            })
        }
        "choice" => {
            let winner = raw.choice.ok_or_else(|| Error::Judge {
                status: 0,
                message: format!("answer {id}: choice field missing"),
            })?;
            let probs = raw.probabilities.unwrap_or_default();
            let p1 = probs.get(&winner).copied().unwrap_or(0.0) as f32;
            let p2 = probs
                .iter()
                .filter(|(k, _)| **k != winner)
                .map(|(_, v)| *v as f32)
                .fold(0.0f32, f32::max);
            let margin = p1 - p2; // D40: runner-up gap, not |P − 0.5|
            Ok(Answer {
                qtype: QType::Choice,
                value: AnswerValue::Choice(winner),
                probability: p1,
                margin,
                gate: gate(margin, threshold),
                confidence: raw.confidence.unwrap_or(0.0) as f32,
                probabilities: probs.into_iter().map(|(k, v)| (k, v as f32)).collect(),
                legend: None,
            })
        }
        "score" => {
            let mean = raw.score.ok_or_else(|| Error::Judge {
                status: 0,
                message: format!("answer {id}: score field missing"),
            })?;
            let probs = raw.probabilities.unwrap_or_default();
            let mode = probs
                .iter()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(k, _)| k.clone());
            let probability = mode.as_ref().and_then(|m| probs.get(m)).copied().unwrap_or(0.0) as f32;
            let confidence = raw.confidence.unwrap_or(0.0) as f32;
            Ok(Answer {
                qtype: QType::Score,
                value: AnswerValue::Score(mean),
                probability,
                margin: confidence, // D40: score flags on confidence (uncalibrated, Q4)
                gate: gate(confidence, threshold),
                confidence,
                probabilities: probs.into_iter().map(|(k, v)| (k, v as f32)).collect(),
                legend: raw.legend,
            })
        }
        other => Err(Error::Judge {
            status: 0,
            message: format!("answer {id}: unknown question type {other}"),
        }),
    }
}

#[async_trait]
impl Judge for SystemOneJudge {
    fn model(&self) -> &str {
        &self.model
    }

    async fn caps(&self) -> Result<JudgeCaps> {
        if self.gemini_mode {
            return self
                .caps
                .get_or_try_init(|| async {
                    Ok(JudgeCaps {
                        max_choice: 255,
                        min_choice: 2,
                        max_score: 255,
                        min_score: 2,
                        max_state_bytes: 256 * 1024,
                        max_batch: 64,
                        max_questions: 1000,
                    })
                })
                .await
                .cloned();
        }
        self.caps.get_or_try_init(|| caps::discover(self)).await.cloned()
    }

    fn seed_caps(&self, caps: JudgeCaps) {
        let _ = self.caps.set(caps);
    }

    async fn ask(&self, state: &Value, questions: &Questions, opts: &ReasonOpts) -> Result<Judgement> {
        let caps = self.caps().await?;
        budget::check_with_budget(
            state,
            questions,
            &caps,
            opts.state_budget_override.unwrap_or_else(|| budget::state_budget(&caps)),
        )?;
        let t0 = std::time::Instant::now();
        let mut retried = false;
        let (response, raw_request, state_sha256) = match self.ask_raw(state, questions).await {
            Ok(ok) => ok,
            Err(Error::Judge { status: 500, ref message })
                if message.contains("OutOfMemory") || message.contains("mlx runner failed") =>
            {
                // Transient MLX Metal runner panic on tight unified-memory hosts:
                // Ollama tears down and frees the crashed runner immediately, so
                // one clean retry after a brief pause recovers without losing work.
                retried = true;
                eprintln!(
                    "epistia: transient MLX HTTP 500 on {} after {}ms; retrying once after 1500ms",
                    self.model,
                    t0.elapsed().as_millis()
                );
                tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
                self.ask_raw(state, questions).await?
            }
            Err(e) => return Err(e),
        };
        let duration_ms = t0.elapsed().as_millis() as u64;
        let raw_answers: BTreeMap<String, RawAnswer> =
            serde_json::from_value(response.get("answers").cloned().unwrap_or(Value::Null))
                .map_err(|e| Error::Judge { status: 0, message: format!("answers unparseable: {e}") })?;
        let mut answers = BTreeMap::new();
        for (id, raw) in raw_answers {
            answers.insert(id.clone(), parse_answer(&id, raw, opts.margin)?);
        }
        let usage: RawUsage = serde_json::from_value(response.get("usage").cloned().unwrap_or(Value::Null))
            .unwrap_or(RawUsage { input_tokens: 0, output_tokens: 0 });
        Ok(Judgement {
            model: self.model.clone(),
            answers,
            usage: Usage { input_tokens: usage.input_tokens, output_tokens: usage.output_tokens },
            state_sha256,
            raw_request,
            raw_response: response.to_string(),
            decision_id: None,
            duration_ms,
            retried,
        })
    }
}

pub fn sha256_hex(s: &str) -> String {
    Sha256::digest(s.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

#[async_trait]
impl Judge for Box<dyn Judge> {
    fn model(&self) -> &str { (**self).model() }
    async fn caps(&self) -> Result<JudgeCaps> { (**self).caps().await }
    fn seed_caps(&self, caps: JudgeCaps) { (**self).seed_caps(caps) }
    async fn ask(&self, state: &Value, questions: &Questions, opts: &ReasonOpts) -> Result<Judgement> { (**self).ask(state, questions, opts).await }
}

#[async_trait]
impl Judge for std::sync::Arc<dyn Judge> {
    fn model(&self) -> &str { (**self).model() }
    async fn caps(&self) -> Result<JudgeCaps> { (**self).caps().await }
    fn seed_caps(&self, caps: JudgeCaps) { (**self).seed_caps(caps) }
    async fn ask(&self, state: &Value, questions: &Questions, opts: &ReasonOpts) -> Result<Judgement> { (**self).ask(state, questions, opts).await }
}

#[cfg(test)]
mod tests {
    use super::SystemOneJudge;

    #[test]
    fn endpoint_url_preserves_legacy_base_urls_and_accepts_full_decision_paths() {
        // Legacy local Ollama / TypeSafe base URLs still append /v1/systemone
        let local = SystemOneJudge::new("http://127.0.0.1:11434/", "kev:9b-nvfp4", None);
        assert_eq!(local.endpoint_url(), "http://127.0.0.1:11434/v1/systemone");

        let direct = SystemOneJudge::new("https://api.typesafe.ai", "jev-latest", Some("k".into()));
        assert_eq!(direct.endpoint_url(), "https://api.typesafe.ai/v1/systemone");

        // OpenRouter Decisions API & explicit full endpoints are used verbatim
        let openrouter = SystemOneJudge::new(
            "https://openrouter.ai/api/alpha/decisions/",
            "typesafe/jev-latest",
            Some("or-key".into()),
        );
        assert_eq!(
            openrouter.endpoint_url(),
            "https://openrouter.ai/api/alpha/decisions"
        );

        let explicit = SystemOneJudge::new("https://api.typesafe.ai/v1/systemone", "jev-latest", None);
        assert_eq!(explicit.endpoint_url(), "https://api.typesafe.ai/v1/systemone");
    }

    #[test]
    fn margin_gate_handles_ieee754_boundary_values_cleanly() {
        use super::{gate, Gate};
        assert_eq!(gate((0.70_f32 - 0.50_f32).abs(), 0.20_f32), Gate::Accepted);
        assert_eq!(gate((0.30_f32 - 0.50_f32).abs(), 0.20_f32), Gate::Accepted);
        assert_eq!(gate((0.80_f32 - 0.50_f32).abs(), 0.30_f32), Gate::Accepted);
        assert_eq!(gate((0.69_f32 - 0.50_f32).abs(), 0.20_f32), Gate::BelowMargin);
        assert_eq!(gate((0.31_f32 - 0.50_f32).abs(), 0.20_f32), Gate::BelowMargin);
    }
}
