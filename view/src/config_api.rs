//! Studio Settings API (`/api/config` & `/api/config/test`).
//!
//! Allows users to inspect and edit server/provider settings (`embedder`, `judge`,
//! `llm`, hybrid profiles) directly from Epistia Studio, test live connections +
//! discover available models, and hot-reload the active `Epistia` instance.
//!
//! Security:
//! - Never returns resolved secret values (only `${ENV_VAR}` references or `api_key_configured: true`).
//! - Writing configuration & probing endpoints require `--allow-debug`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use epistia::config::{Config, EmbedderConfig, JudgeConfig, LlmProfileConfig};
use epistia::{Epistia, Embedder, Judge, Questions, ReasonOpts};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::api::AppState;

fn sidecar_path_for(db: &Path) -> PathBuf {
    let mut p = db.as_os_str().to_os_string();
    p.push(".yaml");
    PathBuf::from(p)
}

fn default_yaml_path_for(state: &AppState) -> Option<PathBuf> {
    if let Some(dir) = &state.db_dir {
        return Some(dir.join("default.yaml"));
    }
    state
        .core_path()
        .and_then(|p| p.parent().map(|d| d.join("default.yaml")))
}

fn is_env_ref(s: &str) -> bool {
    let t = s.trim();
    t.starts_with("${") && t.ends_with('}') && t.len() > 3
}

/// Sanitize an `api_key` before sending to the browser:
/// - `${ENV_VAR}` references are returned verbatim (safe to edit).
/// - Non-empty literal secrets are redacted to `""` with `configured = true`.
fn sanitize_api_key(key: &Option<String>) -> (String, bool) {
    match key.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        None => (String::new(), false),
        Some(k) if is_env_ref(k) => (k.to_string(), true),
        Some(_) => (String::new(), true),
    }
}

/// Resolve an incoming `api_key` update from the UI:
/// - `clear == true` -> `None`
/// - non-empty `incoming` -> `Some(incoming)`
/// - empty `incoming` -> keep `existing` (so editing other fields never wipes a literal key)
fn merge_api_key(incoming: Option<&str>, clear: bool, existing: Option<String>) -> Option<String> {
    if clear {
        return None;
    }
    match incoming.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) => Some(v.to_string()),
        None => existing,
    }
}

fn expand_single_env(raw: Option<&str>) -> Result<Option<String>, String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    if let Some(var) = s.strip_prefix("${").and_then(|r| r.strip_suffix('}')) {
        let val = std::env::var(var)
            .map_err(|_| format!("environment variable `{var}` is not set on the server"))?;
        Ok(Some(val))
    } else {
        Ok(Some(s.to_string()))
    }
}

/// Sanitize a PostgreSQL DSN before sending to the browser:
/// - `${ENV_VAR}` references are returned verbatim.
/// - Literal DSNs containing a password (`://user:pass@`) are redacted to `""` with `configured = true`.
/// - Passwordless DSNs (e.g. `postgres://localhost:5432/epistia`) are returned verbatim.
fn sanitize_postgres_dsn(dsn: &Option<String>) -> (String, bool) {
    match dsn.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        None => (String::new(), false),
        Some(s) if is_env_ref(s) => (s.to_string(), true),
        Some(s) => {
            let has_password = s
                .split_once("://")
                .and_then(|(_, rest)| rest.split_once('@'))
                .map(|(auth, _)| auth.contains(':'))
                .unwrap_or(false);
            if has_password {
                (String::new(), true)
            } else {
                (s.to_string(), true)
            }
        }
    }
}

fn validate_postgres_dsn(dsn: &str) -> Result<String, String> {
    let t = dsn.trim();
    if is_env_ref(t) || t.starts_with("postgres://") || t.starts_with("postgresql://") {
        Ok(t.to_string())
    } else {
        Err("store.postgres must start with postgres://, postgresql://, or be an ${ENV_VAR} reference".into())
    }
}

fn validate_http_url(url: &str, field: &str) -> Result<String, String> {
    let t = url.trim();
    if !(t.starts_with("http://") || t.starts_with("https://")) {
        return Err(format!("{field} must start with http:// or https://"));
    }
    Ok(t.to_string())
}

fn round_f32(v: f32) -> f64 {
    ((v as f64) * 10_000.0).round() / 10_000.0
}

fn config_to_safe_json(cfg: &Config) -> Value {
    let embedder = cfg.embedder.as_ref().map(|e| {
        let (api_key, configured) = sanitize_api_key(&e.api_key);
        json!({
            "enabled": !e.base_url.is_empty() && !e.model.is_empty(),
            "provider": e.provider.as_deref().unwrap_or("ollama"),
            "base_url": e.base_url,
            "model": e.model,
            "dim": e.dim.unwrap_or(1024),
            "max_chars": e.max_chars,
            "api_key": api_key,
            "api_key_configured": configured,
        })
    });

    let judge = cfg.judge.as_ref().map(|j| {
        let (api_key, configured) = sanitize_api_key(&j.api_key);
        json!({
            "enabled": !j.base_url.is_empty() && !j.model.is_empty(),
            "provider": j.provider.as_deref().unwrap_or("systemone"),
            "base_url": j.base_url,
            "model": j.model,
            "api_key": api_key,
            "api_key_configured": configured,
            "timeout_secs": j.timeout_secs.unwrap_or(180),
            "max_state_bytes": j.max_state_bytes,
            "default_margin": round_f32(j.default_margin.unwrap_or(0.20)),
            "tag_threshold": round_f32(j.tag_threshold.unwrap_or(0.85)),
            "include_tentative": j.include_tentative.unwrap_or(true),
            "min_tentative_p": round_f32(j.min_tentative_p.unwrap_or(0.50)),
            "corroboration_alpha": round_f32(j.corroboration_alpha.unwrap_or(0.70)),
        })
    });

    let llm = cfg.llm.as_ref().map(|l| {
        let (api_key, configured) = sanitize_api_key(&l.api_key);
        let inferred_provider = l
            .provider
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                if l.base_url
                    .as_deref()
                    .map(|u| u.to_ascii_lowercase().contains("api.anthropic.com"))
                    .unwrap_or(false)
                {
                    "anthropic"
                } else {
                    "openai"
                }
            });
        json!({
            "enabled": l.base_url.as_deref().map(|s| !s.is_empty()).unwrap_or(false)
                && l.model.as_deref().map(|s| !s.is_empty()).unwrap_or(false),
            "provider": inferred_provider,
            "base_url": l.base_url.clone().unwrap_or_default(),
            "model": l.model.clone().unwrap_or_default(),
            "api_key": api_key,
            "api_key_configured": configured,
            "max_tokens": l.max_tokens.unwrap_or(8192),
            "enable_thinking": l.enable_thinking.unwrap_or(false),
            "timeout_secs": l.timeout_secs.unwrap_or(300),
        })
    });

    let profile_names: Vec<String> = cfg.profiles.keys().cloned().collect();
    let (pg_dsn, pg_configured) = sanitize_postgres_dsn(&cfg.store.postgres);

    json!({
        "store": {
            "namespace": cfg.store.namespace,
            "postgres": pg_dsn,
            "postgres_configured": pg_configured,
        },
        "embedder": embedder,
        "judge": judge,
        "llm": llm,
        "profile": cfg.profile,
        "fallback_profile": cfg.fallback_profile,
        "fallback_cooldown_secs": cfg.fallback_cooldown_secs.unwrap_or(300),
        "profiles": profile_names,
    })
}

pub fn read_config_payload(state: &AppState) -> Value {
    let core_path = state.core_path();
    let sidecar_path = core_path.as_deref().map(sidecar_path_for);
    let default_path = default_yaml_path_for(state);

    let sidecar_cfg = sidecar_path
        .as_deref()
        .filter(|p| p.exists())
        .and_then(|p| Config::from_file_raw(p).ok());
    let default_cfg = default_path
        .as_deref()
        .filter(|p| p.exists())
        .and_then(|p| Config::from_file_raw(p).ok());

    // Effective editable view: default.yaml merged with <db>.yaml (still raw/unexpanded!)
    let mut effective = default_cfg.clone().unwrap_or_default();
    if let Some(sc) = sidecar_cfg.clone() {
        effective.merge(sc);
    }

    let c = state.epistia();
    let docling_url = std::env::var("EPISTIA_DOCLING_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| epistia_convert::DEFAULT_DOCLING_URL.to_string());

    json!({
        "allow_debug": state.allow_debug,
        "can_save_sidecar": sidecar_path.is_some(),
        "can_save_default": default_path.is_some(),
        "sidecar_path": sidecar_path.as_ref().map(|p| p.display().to_string()),
        "sidecar_exists": sidecar_path.as_ref().map(|p| p.exists()).unwrap_or(false),
        "default_path": default_path.as_ref().map(|p| p.display().to_string()),
        "default_exists": default_path.as_ref().map(|p| p.exists()).unwrap_or(false),
        "docling_url": docling_url,
        "postgres_compiled": cfg!(feature = "postgres"),
        "effective": config_to_safe_json(&effective),
        "sidecar": sidecar_cfg.as_ref().map(config_to_safe_json),
        "default_yaml": default_cfg.as_ref().map(config_to_safe_json),
        "runtime": {
            "active_profile": c.active_profile(),
            "fallback_profile": c.fallback_profile(),
            "available_profiles": c.available_profiles(),
            "embedder": c.embedder().map(|e| json!({"model": e.model(), "dim": e.dim()})),
            "judge": c.judge_provider().map(|j| json!({"model": j.model()})),
        }
    })
}

#[derive(Deserialize)]
pub struct SaveEmbedderInput {
    #[serde(default)]
    pub enabled: bool,
    pub provider: Option<String>,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub model: String,
    pub dim: Option<usize>,
    pub max_chars: Option<usize>,
    pub api_key: Option<String>,
    #[serde(default)]
    pub clear_api_key: bool,
}

#[derive(Deserialize)]
pub struct SaveJudgeInput {
    #[serde(default)]
    pub enabled: bool,
    pub provider: Option<String>,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub model: String,
    pub api_key: Option<String>,
    #[serde(default)]
    pub clear_api_key: bool,
    pub timeout_secs: Option<u64>,
    pub max_state_bytes: Option<usize>,
    pub default_margin: Option<f32>,
    pub tag_threshold: Option<f32>,
    pub include_tentative: Option<bool>,
    pub min_tentative_p: Option<f32>,
    pub corroboration_alpha: Option<f32>,
}

#[derive(Deserialize)]
pub struct SaveLlmInput {
    #[serde(default)]
    pub enabled: bool,
    pub provider: Option<String>,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub model: String,
    pub api_key: Option<String>,
    #[serde(default)]
    pub clear_api_key: bool,
    pub max_tokens: Option<u32>,
    pub enable_thinking: Option<bool>,
    pub timeout_secs: Option<u64>,
}

#[derive(Deserialize)]
pub struct SaveConfigReq {
    /// `"sidecar"` (default) or `"default"` (`default.yaml` in db_dir).
    #[serde(default = "default_target")]
    pub target: String,
    pub namespace: Option<String>,
    pub postgres: Option<String>,
    #[serde(default)]
    pub clear_postgres: bool,
    pub embedder: Option<SaveEmbedderInput>,
    pub judge: Option<SaveJudgeInput>,
    pub llm: Option<SaveLlmInput>,
    pub profile: Option<String>,
    pub fallback_profile: Option<String>,
    pub fallback_cooldown_secs: Option<u64>,
    #[serde(default = "default_true")]
    pub reload: bool,
}

fn default_target() -> String {
    "sidecar".to_string()
}

fn default_true() -> bool {
    true
}

pub async fn save_config(state: &AppState, req: SaveConfigReq) -> Result<Value, String> {
    let target_path = match req.target.as_str() {
        "sidecar" => state
            .core_path()
            .map(|p| sidecar_path_for(&p))
            .ok_or_else(|| {
                "cannot save sidecar: no on-disk database path configured (in-memory DB)".to_string()
            })?,
        "default" => default_yaml_path_for(state).ok_or_else(|| {
            "cannot save default.yaml: no database directory configured".to_string()
        })?,
        other => return Err(format!("invalid target '{other}': use 'sidecar' or 'default'")),
    };

    let mut cfg = if target_path.exists() {
        Config::from_file_raw(&target_path).unwrap_or_default()
    } else {
        Config::default()
    };

    if let Some(ns) = req.namespace {
        let trimmed = ns.trim().to_string();
        cfg.store.namespace = if trimmed.is_empty() { None } else { Some(trimmed) };
    }

    if req.clear_postgres {
        cfg.store.postgres = None;
    } else if let Some(pg) = req.postgres {
        let trimmed = pg.trim();
        if !trimmed.is_empty() {
            cfg.store.postgres = Some(validate_postgres_dsn(trimmed)?);
        }
    }

    if let Some(e_in) = req.embedder {
        if e_in.enabled {
            let base_url = validate_http_url(&e_in.base_url, "embedder.base_url")?;
            let model = e_in.model.trim().to_string();
            if model.is_empty() {
                return Err("embedder.model is required when embedder is enabled".into());
            }
            let existing_key = cfg.embedder.as_ref().and_then(|e| e.api_key.clone());
            cfg.embedder = Some(EmbedderConfig {
                provider: Some(
                    e_in.provider
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("ollama")
                        .to_string(),
                ),
                base_url,
                model,
                dim: e_in.dim.or(Some(1024)),
                api_key: merge_api_key(e_in.api_key.as_deref(), e_in.clear_api_key, existing_key),
                max_chars: e_in.max_chars,
            });
        } else {
            cfg.embedder = None;
        }
    }

    if let Some(j_in) = req.judge {
        if j_in.enabled {
            let base_url = validate_http_url(&j_in.base_url, "judge.base_url")?;
            let model = j_in.model.trim().to_string();
            if model.is_empty() {
                return Err("judge.model is required when judge is enabled".into());
            }
            let existing_key = cfg.judge.as_ref().and_then(|j| j.api_key.clone());
            cfg.judge = Some(JudgeConfig {
                provider: Some(
                    j_in.provider
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("systemone")
                        .to_string(),
                ),
                base_url,
                model,
                api_key: merge_api_key(j_in.api_key.as_deref(), j_in.clear_api_key, existing_key),
                timeout_secs: j_in.timeout_secs,
                max_state_bytes: j_in.max_state_bytes,
                default_margin: j_in.default_margin.map(|m| m.clamp(0.0, 0.5)),
                tag_threshold: j_in.tag_threshold.map(|t| t.clamp(0.5, 0.99)),
                include_tentative: j_in.include_tentative,
                min_tentative_p: j_in.min_tentative_p.map(|p| p.clamp(0.3, 0.95)),
                corroboration_alpha: j_in.corroboration_alpha.map(|a| a.clamp(0.0, 1.0)),
            });
        } else {
            cfg.judge = None;
        }
    }

    if let Some(l_in) = req.llm {
        if l_in.enabled {
            let base_url = validate_http_url(&l_in.base_url, "llm.base_url")?;
            let model = l_in.model.trim().to_string();
            if model.is_empty() {
                return Err("llm.model is required when llm is enabled".into());
            }
            let existing_key = cfg.llm.as_ref().and_then(|l| l.api_key.clone());
            cfg.llm = Some(LlmProfileConfig {
                provider: l_in
                    .provider
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from),
                base_url: Some(base_url),
                model: Some(model),
                api_key: merge_api_key(l_in.api_key.as_deref(), l_in.clear_api_key, existing_key),
                max_tokens: l_in.max_tokens,
                enable_thinking: l_in.enable_thinking,
                timeout_secs: l_in.timeout_secs,
            });
        } else {
            cfg.llm = None;
        }
    }

    if let Some(p) = req.profile {
        let t = p.trim().to_string();
        cfg.profile = if t.is_empty() { None } else { Some(t) };
    }
    if let Some(fb) = req.fallback_profile {
        let t = fb.trim().to_string();
        cfg.fallback_profile = if t.is_empty() { None } else { Some(t) };
    }
    if let Some(cd) = req.fallback_cooldown_secs {
        cfg.fallback_cooldown_secs = Some(cd);
    }

    cfg.write_yaml_atomic(&target_path)
        .map_err(|e| format!("failed to write {}: {e}", target_path.display()))?;

    let mut reloaded = false;
    let mut reload_warning: Option<String> = None;
    if req.reload {
        if let Some(core_path) = state.core_path() {
            match Epistia::builder().sqlite(&core_path).build().await {
                Ok(new_c) => {
                    state.swap_active(Arc::new(new_c), core_path);
                    reloaded = true;
                }
                Err(e) => {
                    reload_warning = Some(format!(
                        "Config saved to {}, but live reload reported: {e}",
                        target_path.display()
                    ));
                }
            }
        }
    }

    Ok(json!({
        "saved": true,
        "path": target_path.display().to_string(),
        "reloaded": reloaded,
        "warning": reload_warning,
        "config": read_config_payload(state),
    }))
}

#[derive(Deserialize)]
pub struct TestConnectionReq {
    /// `"embedder"` | `"judge"` | `"llm"` | `"docling"`
    pub role: String,
    pub provider: Option<String>,
    pub base_url: String,
    pub model: Option<String>,
    pub dim: Option<usize>,
    pub api_key: Option<String>,
}

async fn fetch_model_ids(
    client: &reqwest::Client,
    url: &str,
    api_key: Option<&str>,
    anthropic_headers: bool,
) -> Vec<String> {
    let mut req = client.get(url);
    if anthropic_headers {
        req = req.header("anthropic-version", "2023-06-01");
        if let Some(k) = api_key {
            req = req.header("x-api-key", k);
        }
    } else if let Some(k) = api_key {
        req = req.bearer_auth(k);
    }
    if let Ok(resp) = req.send().await {
        if resp.status().is_success() {
            if let Ok(text) = resp.text().await {
                if let Ok(v) = serde_json::from_str::<Value>(&text) {
                    if let Some(arr) = v.get("data").and_then(|d| d.as_array()) {
                        let mut models: Vec<String> = arr
                            .iter()
                            .filter_map(|m| {
                                m.get("id")
                                    .and_then(|id| id.as_str())
                                    .map(|s| s.strip_prefix("models/").unwrap_or(s).to_string())
                            })
                            .collect();
                        models.sort();
                        if !models.is_empty() {
                            return models;
                        }
                    }
                }
            }
        }
    }
    Vec::new()
}

async fn discover_models(
    client: &reqwest::Client,
    role: &str,
    provider: Option<&str>,
    base_url: &str,
    api_key: Option<&str>,
) -> Vec<String> {
    let base = base_url.trim_end_matches('/');
    let lower = base.to_ascii_lowercase();

    // 1. Anthropic native `/v1/models`
    if provider.is_some_and(|p| p.eq_ignore_ascii_case("anthropic") || p.eq_ignore_ascii_case("claude"))
        || lower.contains("api.anthropic.com")
    {
        let url = if base.ends_with("/v1") {
            format!("{base}/models")
        } else {
            format!("{base}/v1/models")
        };
        return fetch_model_ids(client, &url, api_key, true).await;
    }

    // 2. OpenRouter specialized catalogs for embeddings & calibrated decision models
    if lower.contains("openrouter.ai") {
        if role == "embedder" {
            let m = fetch_model_ids(
                client,
                "https://openrouter.ai/api/v1/embeddings/models",
                api_key,
                false,
            )
            .await;
            if !m.is_empty() {
                return m;
            }
        } else if role == "judge" {
            let m = fetch_model_ids(
                client,
                "https://openrouter.ai/api/v1/models?output_modalities=decisions",
                api_key,
                false,
            )
            .await;
            if !m.is_empty() {
                return m;
            }
        }
    }

    // 3. OpenAI-compatible `/models` (OpenAI, OpenRouter, Google Gemini `/v1beta/openai`, vLLM, llama.cpp)
    let openai_url = if base.ends_with("/v1")
        || base.ends_with("/api/v1")
        || base.ends_with("/v1beta/openai")
        || base.ends_with("/openai")
    {
        format!("{base}/models")
    } else {
        format!("{base}/v1/models")
    };
    let models = fetch_model_ids(client, &openai_url, api_key, false).await;
    if !models.is_empty() {
        return models;
    }

    // 4. Local Ollama `/api/tags`
    let ollama_url = format!("{base}/api/tags");
    if let Ok(resp) = client.get(&ollama_url).send().await {
        if resp.status().is_success() {
            if let Ok(text) = resp.text().await {
                if let Ok(v) = serde_json::from_str::<Value>(&text) {
                    if let Some(arr) = v.get("models").and_then(|m| m.as_array()) {
                        let mut models: Vec<String> = arr
                            .iter()
                            .filter_map(|m| {
                                m.get("name").and_then(|n| n.as_str()).map(String::from)
                            })
                            .collect();
                        models.sort();
                        return models;
                    }
                }
            }
        }
    }
    Vec::new()
}

pub async fn test_connection(req: TestConnectionReq) -> Value {
    let t0 = Instant::now();
    if req.role == "postgres" {
        let dsn_raw = match validate_postgres_dsn(&req.base_url) {
            Ok(d) => d,
            Err(e) => {
                return json!({
                    "ok": false,
                    "role": "postgres",
                    "message": e,
                    "discovered_models": [],
                });
            }
        };
        let dsn = match expand_single_env(Some(&dsn_raw)) {
            Ok(Some(d)) => d,
            Ok(None) => {
                return json!({
                    "ok": false,
                    "role": "postgres",
                    "message": "PostgreSQL DSN is empty.",
                    "discovered_models": [],
                });
            }
            Err(e) => {
                return json!({
                    "ok": false,
                    "role": "postgres",
                    "message": e,
                    "discovered_models": [],
                });
            }
        };
        #[cfg(feature = "postgres")]
        {
            return match epistia::PostgresStore::connect(&dsn).await {
                Ok(_store) => json!({
                    "ok": true,
                    "role": "postgres",
                    "latency_ms": t0.elapsed().as_millis() as u64,
                    "message": "Connected to PostgreSQL and verified Schema v9 + pgvector extension.",
                    "discovered_models": [],
                }),
                Err(e) => json!({
                    "ok": false,
                    "role": "postgres",
                    "latency_ms": t0.elapsed().as_millis() as u64,
                    "message": format!("PostgreSQL connection failed: {e}"),
                    "discovered_models": [],
                }),
            };
        }
        #[cfg(not(feature = "postgres"))]
        {
            let _ = dsn;
            return json!({
                "ok": false,
                "role": "postgres",
                "latency_ms": t0.elapsed().as_millis() as u64,
                "message": "DSN syntax is valid, but this epistia-view binary was compiled without the `postgres` feature. Rebuild with: cargo build --release -p epistia-view --features postgres",
                "discovered_models": [],
            });
        }
    }

    let base_url = match validate_http_url(&req.base_url, "base_url") {
        Ok(u) => u,
        Err(e) => {
            return json!({
                "ok": false,
                "role": req.role,
                "message": e,
                "discovered_models": [],
            });
        }
    };
    let api_key = match expand_single_env(req.api_key.as_deref()) {
        Ok(k) => k,
        Err(e) => {
            return json!({
                "ok": false,
                "role": req.role,
                "message": e,
                "discovered_models": [],
            });
        }
    };

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .expect("reqwest client");

    match req.role.as_str() {
        "embedder" => {
            let discovered = discover_models(&client, "embedder", req.provider.as_deref(), &base_url, api_key.as_deref()).await;
            let model = req.model.as_deref().map(str::trim).unwrap_or("");
            if model.is_empty() {
                let ok = !discovered.is_empty();
                return json!({
                    "ok": ok,
                    "role": "embedder",
                    "latency_ms": t0.elapsed().as_millis() as u64,
                    "message": if ok {
                        format!("Connected ({} model(s) discovered). Select a model to verify embedding dim.", discovered.len())
                    } else {
                        "Could not list models and no model name was specified.".into()
                    },
                    "discovered_models": discovered,
                });
            }
            let dim = req.dim.unwrap_or(1024);
            let provider = req.provider.as_deref().unwrap_or("ollama");
            let res = match provider {
                "voyage" | "voyageai" => {
                    let e = epistia::embed::voyage(&base_url, model, dim, api_key.clone());
                    e.embed(&["epistia connection test".to_string()]).await
                }
                "openai" | "openai_compat" | "gemini" | "openrouter" => {
                    let e = epistia::embed::openai_compat(&base_url, model, dim, api_key.clone());
                    e.embed(&["epistia connection test".to_string()]).await
                }
                _ => {
                    let e = epistia::embed::ollama(&base_url, model, dim);
                    e.embed(&["epistia connection test".to_string()]).await
                }
            };
            match res {
                Ok(vecs) => {
                    let actual_dim = vecs.first().map(|v| v.len()).unwrap_or(0);
                    json!({
                        "ok": true,
                        "role": "embedder",
                        "latency_ms": t0.elapsed().as_millis() as u64,
                        "dim_actual": actual_dim,
                        "message": format!("Connected! Embedded probe returned {actual_dim}-dim vector."),
                        "discovered_models": discovered,
                    })
                }
                Err(e) => json!({
                    "ok": false,
                    "role": "embedder",
                    "latency_ms": t0.elapsed().as_millis() as u64,
                    "message": format!("Embedder probe failed: {e}"),
                    "discovered_models": discovered,
                }),
            }
        }
        "judge" => {
            let discovered = discover_models(&client, "judge", req.provider.as_deref(), &base_url, api_key.as_deref()).await;
            let model = req.model.as_deref().map(str::trim).unwrap_or("");
            if model.is_empty() {
                return json!({
                    "ok": false,
                    "role": "judge",
                    "latency_ms": t0.elapsed().as_millis() as u64,
                    "message": "Provide a judge model name to test.",
                    "discovered_models": discovered,
                });
            }
            let provider = req.provider.as_deref().unwrap_or("systemone");
            let state_probe = json!({"fact": "Water freezes at 0 degrees Celsius."});
            let qs = Questions::new().noul("probe", "Water freezes at 0 degrees Celsius.");
            let opts = ReasonOpts::default();
            let mut j = epistia::judge::systemone(&base_url, model, api_key.clone())
                .with_timeout(Duration::from_secs(25));
            if provider.eq_ignore_ascii_case("gemini") || provider.eq_ignore_ascii_case("google") {
                j = j.with_gemini_mode(true);
            }
            let res = j.ask(&state_probe, &qs, &opts).await;
            match res {
                Ok(judgement) => {
                    let p = judgement
                        .answers
                        .get("probe")
                        .map(|a| a.probability)
                        .unwrap_or(0.0);
                    json!({
                        "ok": true,
                        "role": "judge",
                        "latency_ms": t0.elapsed().as_millis() as u64,
                        "message": format!("Judge '{model}' ({provider}) responded cleanly (probe p={p:.3})."),
                        "discovered_models": discovered,
                    })
                }
                Err(e) => json!({
                    "ok": false,
                    "role": "judge",
                    "latency_ms": t0.elapsed().as_millis() as u64,
                    "message": format!("Judge probe failed: {e}"),
                    "discovered_models": discovered,
                }),
            }
        }
        "llm" => {
            let discovered = discover_models(&client, "llm", req.provider.as_deref(), &base_url, api_key.as_deref()).await;
            let ok = !discovered.is_empty();
            json!({
                "ok": ok,
                "role": "llm",
                "latency_ms": t0.elapsed().as_millis() as u64,
                "message": if ok {
                    format!("Connected! Discovered {} model(s).", discovered.len())
                } else {
                    "Server unreachable or did not expose /v1/models or /api/tags.".into()
                },
                "discovered_models": discovered,
            })
        }
        "docling" => {
            let url = format!("{}/health", base_url.trim_end_matches('/'));
            match client.get(&url).send().await {
                Ok(r) if r.status().is_success() => json!({
                    "ok": true,
                    "role": "docling",
                    "latency_ms": t0.elapsed().as_millis() as u64,
                    "message": format!("Docling Serve healthy ({url})."),
                    "discovered_models": [],
                }),
                Ok(r) => json!({
                    "ok": false,
                    "role": "docling",
                    "latency_ms": t0.elapsed().as_millis() as u64,
                    "message": format!("Docling Serve returned HTTP {}.", r.status()),
                    "discovered_models": [],
                }),
                Err(e) => json!({
                    "ok": false,
                    "role": "docling",
                    "latency_ms": t0.elapsed().as_millis() as u64,
                    "message": format!("Docling Serve unreachable: {e}"),
                    "discovered_models": [],
                }),
            }
        }
        other => json!({
            "ok": false,
            "role": other,
            "message": format!("unknown role '{other}'"),
            "discovered_models": [],
        }),
    }
}
