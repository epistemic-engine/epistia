//! Configurable OpenAI-compatible LLM client for `epistia-ingest`.
//!
//! Supports both local servers (default `http://127.0.0.1:11434`, Ollama / llama.cpp)
//! and OpenAI-compatible cloud APIs via `api_key`
//! (with `${ENV_VAR}` expansion in `<db>.yaml` `llm:` or `EPISTIA_LLM_*`).
//! Reuses a single `reqwest::Client` across all units/documents.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

pub const DEFAULT_LLM_URL: &str = "http://127.0.0.1:11434";
pub const DEFAULT_LLM_MODEL: &str = "qwen3:8b";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmConfig {
    /// `"openai"` (default — OpenAI, Gemini OpenAI-compat, OpenRouter, Ollama, DeepSeek, Groq, vLLM)
    /// or `"anthropic"` (native Anthropic `/v1/messages` API).
    #[serde(default)]
    pub provider: Option<String>,
    pub base_url: String,
    pub model: String,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default)]
    pub enable_thinking: bool,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
}

fn default_max_tokens() -> u32 {
    8192
}

fn default_timeout_secs() -> u64 {
    300
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            provider: None,
            base_url: DEFAULT_LLM_URL.into(),
            model: DEFAULT_LLM_MODEL.into(),
            api_key: None,
            max_tokens: default_max_tokens(),
            enable_thinking: false,
            timeout_secs: default_timeout_secs(),
        }
    }
}

impl LlmConfig {
    fn from_profile_cfg(p: &epistia::LlmProfileConfig) -> Self {
        let mut cfg = Self::default();
        if let Some(prov) = &p.provider {
            if !prov.trim().is_empty() {
                cfg.provider = Some(prov.trim().to_string());
            }
        }
        if let Some(u) = &p.base_url {
            if !u.trim().is_empty() {
                cfg.base_url = u.clone();
            }
        }
        if let Some(m) = &p.model {
            if !m.trim().is_empty() {
                cfg.model = m.clone();
            }
        }
        if let Some(k) = &p.api_key {
            cfg.api_key = expand_env_ref(k);
        }
        if let Some(t) = p.max_tokens {
            cfg.max_tokens = t;
        }
        if let Some(b) = p.enable_thinking {
            cfg.enable_thinking = b;
        }
        if let Some(s) = p.timeout_secs {
            cfg.timeout_secs = s;
        }
        cfg
    }

    /// Load from `<db>.yaml` (respecting `profiles:` / `profile:` / `EPISTIA_PROFILE` and
    /// legacy top-level `llm:`), then apply `EPISTIA_LLM_*` env overrides.
    pub fn load(core_db: &Path) -> Self {
        Self::load_with_fallback(core_db, None).0
    }

    /// Load `(primary_cfg, optional_fallback_cfg, cooldown)` honoring `<db>.yaml`
    /// `profiles:` / `profile:` / `fallback_profile:`, `EPISTIA_PROFILE`, optional CLI
    /// `profile_override`, and `EPISTIA_LLM_*` overrides.
    pub fn load_with_fallback(
        core_db: &Path,
        profile_override: Option<&str>,
    ) -> (Self, Option<Self>, Duration) {
        Self::try_load_configured(Some(core_db), profile_override)
            .unwrap_or_else(|| (Self::default(), None, Duration::from_secs(epistia::DEFAULT_FALLBACK_COOLDOWN_SECS)))
    }

    /// Load configured LLM settings ONLY if an `llm:` section (top-level or via active
    /// `profile:`) or `EPISTIA_LLM_BASE_URL` / `EPISTIA_LLM_MODEL` env var is actually set.
    /// Returns `None` when no LLM is configured so callers can skip straight to offline
    /// deterministic fallbacks without attempting a failing localhost HTTP request.
    pub fn try_load_configured(
        core_db: Option<&Path>,
        profile_override: Option<&str>,
    ) -> Option<(Self, Option<Self>, Duration)> {
        let mut root_cfg = epistia::Config::process_file().unwrap_or_default();
        if let Some(db) = core_db {
            if let Ok(Some(side)) = epistia::Config::sidecar_for(db) {
                root_cfg.merge(side);
            }
        }
        root_cfg.apply_env(std::env::vars());
        if let Some(p) = profile_override.map(str::trim).filter(|s| !s.is_empty()) {
            root_cfg.profile = Some(p.to_string());
        }

        let env_provider = std::env::var("EPISTIA_LLM_PROVIDER")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let env_url = std::env::var("EPISTIA_LLM_BASE_URL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let env_model = std::env::var("EPISTIA_LLM_MODEL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let env_key = std::env::var("EPISTIA_LLM_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let (p_opt, f_opt, cooldown) = match root_cfg.resolve_llm_configs() {
            Ok(res) => res,
            Err(e) => {
                eprintln!("epistia-ingest WARN: llm profile resolution failed ({e})");
                (None, None, root_cfg.fallback_cooldown())
            }
        };

        let has_cfg = p_opt.as_ref().is_some_and(|p| {
            p.base_url.as_deref().is_some_and(|u| !u.trim().is_empty())
                || p.model.as_deref().is_some_and(|m| !m.trim().is_empty())
        });
        if !has_cfg && env_url.is_none() && env_model.is_none() {
            return None;
        }

        let mut primary = p_opt.as_ref().map(Self::from_profile_cfg).unwrap_or_default();
        let fallback = f_opt.as_ref().map(Self::from_profile_cfg);

        if let Some(p) = env_provider {
            primary.provider = Some(p);
        }
        if let Some(u) = env_url {
            primary.base_url = u;
        }
        if let Some(m) = env_model {
            primary.model = m;
        }
        if let Some(k) = env_key {
            primary.api_key = Some(k);
        }
        Some((primary, fallback, cooldown))
    }
}

/// Returns `true` when `base_url` points to a local or private LAN endpoint
/// (loopback, RFC1918 private IPs, `.local`/`.lan`/`.home`/`.internal`, or single-label host).
/// Cloud / non-local endpoints return `false` and automatically qualify for higher concurrency.
pub fn is_local_endpoint(base_url: &str) -> bool {
    let trimmed = base_url.trim();
    let without_scheme = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(trimmed);
    let authority = without_scheme.split('/').next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    }
    .trim()
    .to_ascii_lowercase();

    if host.is_empty()
        || host == "localhost"
        || host == "::1"
        || host == "0.0.0.0"
        || host.ends_with(".local")
        || host.ends_with(".lan")
        || host.ends_with(".home")
        || host.ends_with(".internal")
        || !host.contains('.')
    {
        return true;
    }
    if let Ok(ip) = host.parse::<std::net::Ipv4Addr>() {
        return ip.is_loopback() || ip.is_private() || ip.is_link_local() || ip.is_unspecified();
    }
    false
}

/// Returns `true` ONLY for transport/availability/auth/rate-limit/5xx errors where
/// falling back to a secondary LLM endpoint is safe (never on 400/422 or JSON parse errors).
pub fn is_llm_fallback_eligible(err: &str) -> bool {
    if err.starts_with("llm request:") || err.starts_with("llm response read:") {
        return true;
    }
    if let Some(rest) = err.strip_prefix("llm HTTP ") {
        if let Some(code_str) = rest.split_whitespace().next() {
            if let Ok(code) = code_str.trim_end_matches(':').parse::<u16>() {
                return code == 401 || code == 403 || code == 408 || code == 429 || code >= 500;
            }
        }
    }
    false
}

/// Automatic fallback LLM wrapper with a timed circuit-breaker (TODO #6).
pub struct FallbackLlm {
    primary: Arc<dyn Llm>,
    fallback: Arc<dyn Llm>,
    cooldown: Duration,
    tripped_at: Mutex<Option<Instant>>,
}

impl FallbackLlm {
    pub fn new(primary: Arc<dyn Llm>, fallback: Arc<dyn Llm>, cooldown: Duration) -> Self {
        Self {
            primary,
            fallback,
            cooldown,
            tripped_at: Mutex::new(None),
        }
    }

    pub fn is_tripped(&self) -> bool {
        let mut guard = self.tripped_at.lock().expect("llm fallback mutex");
        match *guard {
            Some(ts) if ts.elapsed() < self.cooldown => true,
            Some(_) => {
                *guard = None;
                false
            }
            None => false,
        }
    }

    fn trip(&self, err: &str) {
        let mut guard = self.tripped_at.lock().expect("llm fallback mutex");
        let already = guard.is_some_and(|ts| ts.elapsed() < self.cooldown);
        *guard = Some(Instant::now());
        if !already {
            eprintln!(
                "epistia-ingest: primary llm '{}' unavailable ({err}); falling back to '{}' for {}s",
                self.primary.model(),
                self.fallback.model(),
                self.cooldown.as_secs()
            );
        }
    }
}

#[async_trait]
impl Llm for FallbackLlm {
    fn model(&self) -> &str {
        if self.is_tripped() {
            self.fallback.model()
        } else {
            self.primary.model()
        }
    }

    fn recommended_concurrency(&self) -> usize {
        if self.is_tripped() {
            self.fallback.recommended_concurrency()
        } else {
            self.primary.recommended_concurrency()
        }
    }

    async fn complete(&self, system: &str, user: &str) -> Result<String, String> {
        if self.is_tripped() {
            return self.fallback.complete(system, user).await;
        }
        match self.primary.complete(system, user).await {
            Ok(out) => Ok(out),
            Err(e) if is_llm_fallback_eligible(&e) => {
                self.trip(&e);
                self.fallback.complete(system, user).await
            }
            Err(e) => Err(e),
        }
    }
}

fn is_anthropic_cfg(cfg: &LlmConfig) -> bool {
    if let Some(p) = cfg.provider.as_deref().map(str::trim) {
        if p.eq_ignore_ascii_case("anthropic") || p.eq_ignore_ascii_case("claude") {
            return true;
        }
    }
    cfg.base_url.to_ascii_lowercase().contains("api.anthropic.com")
}

fn build_single_llm(cfg: LlmConfig) -> Result<Arc<dyn Llm>, String> {
    if is_anthropic_cfg(&cfg) {
        Ok(Arc::new(AnthropicLlm::new(cfg)?))
    } else {
        Ok(Arc::new(OpenAiCompatLlm::new(cfg)?))
    }
}

/// Build an `Llm` client (wrapped in `FallbackLlm` when `fallback` is present).
pub fn build_llm(
    primary: LlmConfig,
    fallback: Option<LlmConfig>,
    cooldown: Duration,
) -> Result<Box<dyn Llm>, String> {
    let p = build_single_llm(primary)?;
    if let Some(fb_cfg) = fallback {
        let f = build_single_llm(fb_cfg)?;
        Ok(Box::new(FallbackLlm::new(p, f, cooldown)))
    } else {
        Ok(Box::new(ArcLlm(p)))
    }
}

struct ArcLlm(Arc<dyn Llm>);

#[async_trait]
impl Llm for ArcLlm {
    fn model(&self) -> &str {
        self.0.model()
    }
    fn recommended_concurrency(&self) -> usize {
        self.0.recommended_concurrency()
    }
    async fn complete(&self, system: &str, user: &str) -> Result<String, String> {
        self.0.complete(system, user).await
    }
}

fn expand_env_ref(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(inner) = trimmed.strip_prefix("${").and_then(|s| s.strip_suffix('}')) {
        std::env::var(inner).ok().filter(|v| !v.trim().is_empty())
    } else {
        Some(trimmed.to_string())
    }
}

/// Minimal text-completion seam so graph-aware extraction stays testable offline
/// and swappable between local llama.cpp/Ollama and cloud providers.
#[async_trait]
pub trait Llm: Send + Sync {
    fn model(&self) -> &str;
    async fn complete(&self, system: &str, user: &str) -> Result<String, String>;
    /// Suggested bounded concurrency for batch tasks (`1` for local/LAN GPU servers,
    /// `4` for non-local/cloud APIs).
    fn recommended_concurrency(&self) -> usize {
        1
    }
}

/// OpenAI-compatible `/v1/chat/completions` client with connection pooling.
#[derive(Clone)]
pub struct OpenAiCompatLlm {
    client: reqwest::Client,
    cfg: LlmConfig,
}

impl OpenAiCompatLlm {
    pub fn new(cfg: LlmConfig) -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(cfg.timeout_secs.max(10)))
            .build()
            .map_err(|e| format!("llm client init: {e}"))?;
        Ok(Self { client, cfg })
    }

    pub fn config(&self) -> &LlmConfig {
        &self.cfg
    }
}

#[async_trait]
impl Llm for OpenAiCompatLlm {
    fn model(&self) -> &str {
        &self.cfg.model
    }

    fn recommended_concurrency(&self) -> usize {
        if is_local_endpoint(&self.cfg.base_url) {
            1
        } else {
            4
        }
    }

    async fn complete(&self, system: &str, user: &str) -> Result<String, String> {
        let mut body = serde_json::json!({
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": self.cfg.max_tokens,
            "temperature": 0.0,
        });
        if self.cfg.api_key.is_none() {
            body["chat_template_kwargs"] = serde_json::json!({
                "enable_thinking": self.cfg.enable_thinking
            });
        }
        let url = resolve_chat_url(&self.cfg.base_url);
        let mut req = self.client.post(url).json(&body);
        if let Some(key) = &self.cfg.api_key {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await.map_err(|e| format!("llm request: {e}"))?;
        let status = resp.status();
        let txt = resp.text().await.map_err(|e| format!("llm response read: {e}"))?;
        if !status.is_success() {
            return Err(format!("llm HTTP {status}: {txt}"));
        }
        let v: serde_json::Value =
            serde_json::from_str(&txt).map_err(|e| format!("llm JSON parse: {e}"))?;
        let content = v["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| "llm response missing choices[0].message.content".to_string())?;
        Ok(content.to_string())
    }
}

pub(crate) fn resolve_chat_url(base_url: &str) -> String {
    let base = base_url.trim_end_matches('/');
    if base.ends_with("/chat/completions") {
        base.to_string()
    } else if base.ends_with("/v1")
        || base.ends_with("/api/v1")
        || base.ends_with("/v1beta/openai")
        || base.ends_with("/openai")
    {
        format!("{base}/chat/completions")
    } else {
        format!("{base}/v1/chat/completions")
    }
}

pub(crate) fn resolve_anthropic_url(base_url: &str) -> String {
    let base = base_url.trim_end_matches('/');
    if base.ends_with("/messages") {
        base.to_string()
    } else if base.ends_with("/v1") {
        format!("{base}/messages")
    } else {
        format!("{base}/v1/messages")
    }
}

pub(crate) fn parse_anthropic_text(v: &serde_json::Value) -> Result<String, String> {
    let blocks = v["content"]
        .as_array()
        .ok_or_else(|| "anthropic response missing content array".to_string())?;
    let mut parts = Vec::new();
    for b in blocks {
        if b["type"].as_str() == Some("text") {
            if let Some(t) = b["text"].as_str() {
                parts.push(t);
            }
        }
    }
    if parts.is_empty() {
        return Err("anthropic response contained no text content block".to_string());
    }
    Ok(parts.join("\n"))
}

/// Native Anthropic Messages API (`/v1/messages`) client for Claude models.
#[derive(Clone)]
pub struct AnthropicLlm {
    client: reqwest::Client,
    cfg: LlmConfig,
}

impl AnthropicLlm {
    pub fn new(cfg: LlmConfig) -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(cfg.timeout_secs.max(10)))
            .build()
            .map_err(|e| format!("llm client init: {e}"))?;
        Ok(Self { client, cfg })
    }
}

#[async_trait]
impl Llm for AnthropicLlm {
    fn model(&self) -> &str {
        &self.cfg.model
    }

    fn recommended_concurrency(&self) -> usize {
        if is_local_endpoint(&self.cfg.base_url) {
            1
        } else {
            4
        }
    }

    async fn complete(&self, system: &str, user: &str) -> Result<String, String> {
        let mut body = serde_json::json!({
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens,
            "temperature": 0.0,
            "messages": [
                {"role": "user", "content": user},
            ],
        });
        if !system.trim().is_empty() {
            body["system"] = serde_json::json!(system);
        }
        let url = resolve_anthropic_url(&self.cfg.base_url);
        let mut req = self
            .client
            .post(url)
            .header("anthropic-version", "2023-06-01")
            .json(&body);
        if let Some(key) = &self.cfg.api_key {
            req = req.header("x-api-key", key);
        }
        let resp = req.send().await.map_err(|e| format!("llm request: {e}"))?;
        let status = resp.status();
        let txt = resp.text().await.map_err(|e| format!("llm response read: {e}"))?;
        if !status.is_success() {
            return Err(format!("llm HTTP {status}: {txt}"));
        }
        let v: serde_json::Value =
            serde_json::from_str(&txt).map_err(|e| format!("llm JSON parse: {e}"))?;
        parse_anthropic_text(&v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_vs_cloud_endpoint_detection_controls_auto_concurrency() {
        for local in [
            "http://127.0.0.1:11434",
            "http://localhost:8080/v1",
            "http://192.168.1.50:8080",
            "http://10.0.0.5:8000/v1",
            "http://172.16.4.12:11434",
            "http://llm-host.local:8080",
            "http://llm-host:8080",
            "http://[::1]:11434",
        ] {
            assert!(is_local_endpoint(local), "expected local: {local}");
        }
        for cloud in [
            "https://openrouter.ai/api/v1",
            "https://api.openai.com/v1",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "https://api.anthropic.com/v1",
        ] {
            assert!(!is_local_endpoint(cloud), "expected non-local/cloud: {cloud}");
        }
    }

    #[test]
    fn resolves_openai_gemini_and_anthropic_urls_and_parses_anthropic() {
        assert_eq!(
            resolve_chat_url("https://api.openai.com/v1"),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            resolve_chat_url("https://openrouter.ai/api/v1/"),
            "https://openrouter.ai/api/v1/chat/completions"
        );
        assert_eq!(
            resolve_chat_url("https://generativelanguage.googleapis.com/v1beta/openai"),
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        );
        assert_eq!(
            resolve_chat_url("http://127.0.0.1:11434"),
            "http://127.0.0.1:11434/v1/chat/completions"
        );
        assert_eq!(
            resolve_anthropic_url("https://api.anthropic.com"),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            resolve_anthropic_url("https://api.anthropic.com/v1/"),
            "https://api.anthropic.com/v1/messages"
        );
        let parsed = parse_anthropic_text(&serde_json::json!({
            "content": [{"type": "text", "text": "hello from claude"}]
        }))
        .unwrap();
        assert_eq!(parsed, "hello from claude");
    }
}
