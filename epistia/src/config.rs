//! Configuration — providers are configuration, not architecture (G7/D16).
//!
//! Precedence (§9, D46): **process config < db sidecar < environment < builder**.
//! Anything set explicitly on the builder wins over everything.
//!
//! - **Process config**: `./epistia.yaml` (standard) or `./epistia.toml`
//!   (fallback), plus `EPISTIA_*` env overrides (`Config::load()`).
//! - **Db sidecar (D46)**: `<dbfile>.yaml` next to the database — e.g.
//!   `project.db` + `project.db.yaml`. The config *belongs to the db*: any
//!   client (View, ingestion, a host project) that opens the file discovers
//!   the providers needed to search and reason over it. The builder merges
//!   the sidecar automatically. `.yml` and `.toml` sidecars are accepted too.
//!
//! The sidecar carries **endpoints** (deployment); the db's `meta` carries
//! **identity** (embedder model + dimension, D17). The sidecar proposes,
//! meta disposes: an incompatible model/dimension is a build error, never
//! silent corruption. Unknown sections (e.g. `view:`) are ignored by the
//! core and available to the layer that owns them.
//!
//! ```yaml
//! # project.db.yaml — travels with project.db
//! embedder:
//!   provider: ollama                  # or "openai"
//!   base_url: http://127.0.0.1:11434
//!   model: qwen3-embedding:4b
//!   dim: 1024                         # must match meta (D17)
//! judge:
//!   base_url: http://127.0.0.1:11434
//!   model: kev:9b-nvfp4               # pin an explicit tag (§9)
//!   timeout_secs: 180
//!   api_key: ${JEV_API_KEY}           # env reference — keep secrets out of the file
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;

use crate::embed::{self, Embedder};
use crate::error::{Error, Result};
use crate::judge::{self, FallbackJudge, Judge, DEFAULT_FALLBACK_COOLDOWN_SECS};

/// §9/§10 provider shape: a base URL, a model name, optionally a key.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct ProviderConfig {
    pub base_url: String,
    pub model: String,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub timeout: Option<Duration>,
}

#[derive(Debug, Clone, Default, Deserialize, serde::Serialize)]
pub struct StoreConfig {
    #[serde(default)]
    pub sqlite: Option<String>,
    /// Optional PostgreSQL connection string (e.g. `postgres://user:pass@host:5432/epistia`).
    /// Used when compiled with Cargo feature `postgres` (override via `EPISTIA_POSTGRES`).
    #[serde(default)]
    pub postgres: Option<String>,
    #[serde(default)]
    pub namespace: Option<String>,
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct EmbedderConfig {
    /// "ollama" (default) or "openai" (OpenAI-compatible /v1/embeddings).
    #[serde(default)]
    pub provider: Option<String>,
    pub base_url: String,
    pub model: String,
    /// Defaults to 1024 (D27). The meta guard (D17) refuses mismatches.
    #[serde(default)]
    pub dim: Option<usize>,
    #[serde(default)]
    pub api_key: Option<String>,
    /// Optional safe character limit for `embed_text` (defaults to `DEFAULT_MAX_EMBED_CHARS = 12_000`; `0` disables).
    #[serde(default)]
    pub max_chars: Option<usize>,
}

#[derive(Debug, Clone, Default, Deserialize, serde::Serialize)]
pub struct JudgeConfig {
    /// Judge provider: `"systemone"` (default — calibrated single-forward-pass decision models
    /// such as System One's Jev or open-weights alternatives like Kev running on Ollama).
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    /// Optional deployment-level cap on state size in bytes (e.g. 24576 on a
    /// shared 16 GB host). Clamps discovered `JudgeCaps::max_state_bytes` at
    /// runtime without overwriting the cached model capabilities in `meta`.
    #[serde(default)]
    pub max_state_bytes: Option<usize>,
    /// Optional domain-specific default decision margin (0.0..=0.5, default 0.20).
    /// Travels with `<db>.yaml` so strict domains (e.g. homelab infra = 0.30)
    /// and exploratory domains (e.g. research = 0.20) each carry their own gate.
    #[serde(default)]
    pub default_margin: Option<f32>,
    /// Optional judge probability threshold for relation tag assignment / induction
    /// (0.50..=0.99, default 0.85). Overridable per call or via `EPISTIA_TAG_THRESHOLD`.
    #[serde(default)]
    pub tag_threshold: Option<f32>,
    /// Whether `tentative` (`proposed` edges with `judge_p >= min_tentative_p`)
    /// participate in graph traversal, PPR, and reasoning with damped weight.
    /// Defaults to `true`. Strict domains (e.g. `homelab`) can set `false`.
    #[serde(default)]
    pub include_tentative: Option<bool>,
    /// Minimum entailment probability for a `proposed` edge to participate as
    /// `tentative` (0.30..=0.95, default `0.50`).
    #[serde(default)]
    pub min_tentative_p: Option<f32>,
    /// Correlation damping factor `alpha` (0.0..=1.0, default `0.70`) for
    /// multi-source log-odds corroboration across distinct `source_id`s.
    #[serde(default)]
    pub corroboration_alpha: Option<f32>,
}

/// Optional LLM config block (`llm:`) shared across `epistia-ingest` and `epistia-ask`
/// inside top-level sidecar config or named `profiles:`.
#[derive(Debug, Clone, Default, Deserialize, serde::Serialize)]
pub struct LlmProfileConfig {
    /// LLM protocol: `"openai"` (default — OpenAI, Gemini OpenAI-compat, OpenRouter, Ollama, DeepSeek, Groq, vLLM)
    /// or `"anthropic"` (native Anthropic `/v1/messages` API; also auto-detected when `base_url` contains `api.anthropic.com`).
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

/// One named hybrid profile (e.g. `cloud` or `local`) bundling `judge:` and `llm:`.
/// Note (D17): `embedder:` stays fixed per database because embeddings define vector identity.
#[derive(Debug, Clone, Default, Deserialize, serde::Serialize)]
pub struct ProfileConfig {
    #[serde(default)]
    pub judge: Option<JudgeConfig>,
    #[serde(default)]
    pub llm: Option<LlmProfileConfig>,
}

#[derive(Debug, Clone, Default, Deserialize, serde::Serialize)]
pub struct Config {
    #[serde(default)]
    pub store: StoreConfig,
    #[serde(default)]
    pub embedder: Option<EmbedderConfig>,
    #[serde(default)]
    pub judge: Option<JudgeConfig>,
    #[serde(default)]
    pub llm: Option<LlmProfileConfig>,
    /// Active profile name from `profiles:` (overridable via `EPISTIA_PROFILE` or `--profile`).
    #[serde(default)]
    pub profile: Option<String>,
    /// Optional automatic fallback profile name when primary provider is unavailable
    /// (set to `"none"` or `""` to explicitly disable inherited fallback on private DBs).
    #[serde(default)]
    pub fallback_profile: Option<String>,
    /// Named hybrid profiles (e.g. `local`, `cloud`).
    #[serde(default)]
    pub profiles: BTreeMap<String, ProfileConfig>,
    /// Circuit-breaker cooldown in seconds after primary fails (default 60s).
    #[serde(default)]
    pub fallback_cooldown_secs: Option<u64>,
}

impl Config {
    /// Process config (`./epistia.yaml`, else `./epistia.toml`) + `EPISTIA_*`
    /// env overrides. Note: when used through the builder, env is applied
    /// again AFTER the db sidecar merge, so the final precedence is
    /// process < sidecar < env < builder (D46).
    pub fn load() -> Result<Self> {
        let mut cfg = Self::process_file()?;
        cfg.apply_env(std::env::vars());
        Ok(cfg)
    }

    /// Process config file only (no env): `epistia.yaml` / `epistia.yml` /
    /// `epistia.toml` in the working directory, first match wins.
    pub fn process_file() -> Result<Self> {
        for name in ["epistia.yaml", "epistia.yml", "epistia.toml"] {
            if Path::new(name).exists() {
                return Self::from_file(name);
            }
        }
        Ok(Self::default())
    }

    /// The db sidecar (D46): `<db_path>.yaml` (or `.yml` / `.toml`), if present.
    pub fn sidecar_for(db_path: impl AsRef<Path>) -> Result<Option<Self>> {
        let db = db_path.as_ref();
        for ext in ["yaml", "yml", "toml"] {
            let mut p = db.as_os_str().to_os_string();
            p.push(format!(".{ext}"));
            let p = PathBuf::from(p);
            if p.exists() {
                return Ok(Some(Self::from_file(&p)?));
            }
        }
        Ok(None)
    }

    /// Parse a YAML/TOML config file WITHOUT expanding `${ENV_VAR}` references
    /// (safe for inspection/editing UIs that must never expose resolved secrets).
    pub fn from_file_raw(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)?;
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        match ext {
            "yaml" | "yml" => serde_norway::from_str(&text)
                .map_err(|e| Error::Config(format!("{}: {e}", path.display()))),
            "toml" => toml::from_str(&text)
                .map_err(|e| Error::Config(format!("{}: {e}", path.display()))),
            other => Err(Error::Config(format!(
                "{}: unsupported config extension {other:?}",
                path.display()
            ))),
        }
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let mut cfg = Self::from_file_raw(path)?;
        cfg.expand_env_refs()?;
        Ok(cfg)
    }

    /// Atomically serialize and write this config to `path` via temp-file + rename.
    pub fn write_yaml_atomic(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let yaml = serde_norway::to_string(self)
            .map_err(|e| Error::Config(format!("config serialize: {e}")))?;
        let mut tmp = path.as_os_str().to_os_string();
        tmp.push(".tmp");
        let tmp_path = PathBuf::from(tmp);
        std::fs::write(&tmp_path, yaml)?;
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Write this config as the sidecar of a db file (`<db>.yaml`).
    pub fn write_sidecar(&self, db_path: impl AsRef<Path>) -> Result<()> {
        let mut p = db_path.as_ref().as_os_str().to_os_string();
        p.push(".yaml");
        self.write_yaml_atomic(PathBuf::from(p))
    }

    /// Field-level merge: `other`'s set fields override `self` (D46
    /// precedence is built by merging in order: process, then sidecar).
    pub fn merge(&mut self, other: Config) {
        if other.store.sqlite.is_some() {
            self.store.sqlite = other.store.sqlite;
        }
        if other.store.postgres.is_some() {
            self.store.postgres = other.store.postgres;
        }
        if other.store.namespace.is_some() {
            self.store.namespace = other.store.namespace;
        }
        if let Some(oe) = other.embedder {
            let e = self.embedder.get_or_insert(EmbedderConfig {
                provider: None,
                base_url: String::new(),
                model: String::new(),
                dim: None,
                api_key: None,
                max_chars: None,
            });
            if oe.provider.is_some() { e.provider = oe.provider; }
            if !oe.base_url.is_empty() { e.base_url = oe.base_url; }
            if !oe.model.is_empty() { e.model = oe.model; }
            if oe.dim.is_some() { e.dim = oe.dim; }
            if oe.api_key.is_some() { e.api_key = oe.api_key; }
            if oe.max_chars.is_some() { e.max_chars = oe.max_chars; }
        }
        if let Some(oj) = other.judge {
            let j = self.judge.get_or_insert_with(JudgeConfig::default);
            merge_judge_into(j, oj);
        }
        if let Some(ol) = other.llm {
            let l = self.llm.get_or_insert_with(LlmProfileConfig::default);
            merge_llm_into(l, ol);
        }
        if other.profile.is_some() {
            self.profile = other.profile;
        }
        if other.fallback_profile.is_some() {
            self.fallback_profile = other.fallback_profile;
        }
        if other.fallback_cooldown_secs.is_some() {
            self.fallback_cooldown_secs = other.fallback_cooldown_secs;
        }
        for (name, prof) in other.profiles {
            let entry = self.profiles.entry(name).or_default();
            if let Some(oj) = prof.judge {
                let j = entry.judge.get_or_insert_with(JudgeConfig::default);
                merge_judge_into(j, oj);
            }
            if let Some(ol) = prof.llm {
                let l = entry.llm.get_or_insert_with(LlmProfileConfig::default);
                merge_llm_into(l, ol);
            }
        }
    }

    /// Expand `${ENV_VAR}` references in top-level `api_key` fields — secrets stay
    /// out of shareable config files. Missing top-level variables are a hard error.
    /// Profile `api_key` references are expanded lazily during profile resolution so
    /// a missing cloud API key can cleanly fall back to a local `fallback_profile`.
    fn expand_env_refs(&mut self) -> Result<()> {
        expand_env_strict(&mut self.store.postgres)?;
        if let Some(e) = &mut self.embedder {
            expand_env_strict(&mut e.api_key)?;
        }
        if let Some(j) = &mut self.judge {
            expand_env_strict(&mut j.api_key)?;
        }
        Ok(())
    }

    /// Apply `EPISTIA_*` overrides. Takes an iterator so tests can supply
    /// synthetic pairs without touching the process environment.
    pub fn apply_env(&mut self, vars: impl IntoIterator<Item = (String, String)>) {
        for (k, v) in vars {
            match k.as_str() {
                "EPISTIA_SQLITE" => self.store.sqlite = Some(v),
                "EPISTIA_POSTGRES" => self.store.postgres = Some(v),
                "EPISTIA_NAMESPACE" => self.store.namespace = Some(v),
                "EPISTIA_PROFILE" => {
                    let t = v.trim();
                    if !t.is_empty() {
                        self.profile = Some(t.to_string());
                    }
                }
                "EPISTIA_FALLBACK_PROFILE" => {
                    self.fallback_profile = Some(v.trim().to_string());
                }
                "EPISTIA_FALLBACK_COOLDOWN_SECS" => {
                    if let Ok(s) = v.parse() {
                        self.fallback_cooldown_secs = Some(s);
                    }
                }
                "EPISTIA_EMBEDDER_PROVIDER" => self.embedder_mut().provider = Some(v),
                "EPISTIA_EMBEDDER_BASE_URL" => self.embedder_mut().base_url = v,
                "EPISTIA_EMBEDDER_MODEL" => self.embedder_mut().model = v,
                "EPISTIA_EMBEDDER_DIM" => {
                    if let Ok(d) = v.parse() {
                        self.embedder_mut().dim = Some(d);
                    }
                }
                "EPISTIA_EMBEDDER_API_KEY" => self.embedder_mut().api_key = Some(v),
                "EPISTIA_EMBEDDER_MAX_CHARS" => {
                    if let Ok(m) = v.parse() {
                        self.embedder_mut().max_chars = Some(m);
                    }
                }
                "EPISTIA_JUDGE_PROVIDER" => self.judge_mut().provider = Some(v),
                "EPISTIA_JUDGE_BASE_URL" => self.judge_mut().base_url = v,
                "EPISTIA_JUDGE_MODEL" => self.judge_mut().model = v,
                "EPISTIA_JUDGE_API_KEY" => self.judge_mut().api_key = Some(v),
                "EPISTIA_JUDGE_TIMEOUT_SECS" => {
                    if let Ok(t) = v.parse() {
                        self.judge_mut().timeout_secs = Some(t);
                    }
                }
                "EPISTIA_JUDGE_MAX_STATE_BYTES" => {
                    if let Ok(b) = v.parse() {
                        self.judge_mut().max_state_bytes = Some(b);
                    }
                }
                "EPISTIA_JUDGE_DEFAULT_MARGIN" => {
                    if let Ok(m) = v.parse::<f32>() {
                        self.judge_mut().default_margin = Some(m.clamp(0.0, 0.5));
                    }
                }
                "EPISTIA_TAG_THRESHOLD" => {
                    if let Ok(t) = v.parse::<f32>() {
                        self.judge_mut().tag_threshold = Some(t.clamp(0.5, 0.99));
                    }
                }
                "EPISTIA_INCLUDE_TENTATIVE" => {
                    let lv = v.trim().to_ascii_lowercase();
                    if matches!(lv.as_str(), "1" | "true" | "yes" | "on") {
                        self.judge_mut().include_tentative = Some(true);
                    } else if matches!(lv.as_str(), "0" | "false" | "no" | "off") {
                        self.judge_mut().include_tentative = Some(false);
                    }
                }
                "EPISTIA_MIN_TENTATIVE_P" => {
                    if let Ok(p) = v.parse::<f32>() {
                        self.judge_mut().min_tentative_p = Some(p.clamp(0.30, 0.95));
                    }
                }
                "EPISTIA_CORROBORATION_ALPHA" => {
                    if let Ok(a) = v.parse::<f32>() {
                        self.judge_mut().corroboration_alpha = Some(a.clamp(0.0, 1.0));
                    }
                }
                _ => {}
            }
        }
    }

    /// Effective active profile name (`None` when using legacy top-level config).
    pub fn effective_profile(&self) -> Option<&str> {
        self.profile
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"))
    }

    /// Effective fallback profile name (`None` when omitted, empty, `"none"`, or equal to active profile).
    pub fn effective_fallback_profile(&self) -> Option<&str> {
        let active = self.effective_profile();
        self.fallback_profile
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"))
            .filter(|&fb| Some(fb) != active)
    }

    pub fn available_profiles(&self) -> Vec<String> {
        self.profiles.keys().cloned().collect()
    }

    pub fn fallback_cooldown(&self) -> Duration {
        Duration::from_secs(
            self.fallback_cooldown_secs
                .unwrap_or(DEFAULT_FALLBACK_COOLDOWN_SECS),
        )
    }

    /// Resolve `(primary_judge_cfg, fallback_judge_cfg)` honoring `profile:` / `fallback_profile:`.
    ///
    /// - Preserves top-level `default_margin` and `tag_threshold` as domain defaults unless
    ///   overridden inside the profile.
    /// - If the primary profile's `${ENV_VAR}` API key is unset AND a valid `fallback_profile`
    ///   exists, logs a notice and promotes the fallback judge cleanly rather than crashing.
    pub fn resolve_judge_configs(&self) -> Result<(Option<JudgeConfig>, Option<JudgeConfig>)> {
        let top_margin = self.judge.as_ref().and_then(|j| j.default_margin);
        let top_tag = self.judge.as_ref().and_then(|j| j.tag_threshold);
        let top_include_tentative = self.judge.as_ref().and_then(|j| j.include_tentative);
        let top_min_tentative_p = self.judge.as_ref().and_then(|j| j.min_tentative_p);
        let top_alpha = self.judge.as_ref().and_then(|j| j.corroboration_alpha);

        let Some(active_name) = self.effective_profile() else {
            return Ok((self.judge.clone(), None));
        };
        let active_prof = self.profiles.get(active_name).ok_or_else(|| {
            Error::Config(format!(
                "unknown profile '{active_name}' (available: {:?})",
                self.available_profiles()
            ))
        })?;

        let resolve_leg = |prof_judge: Option<&JudgeConfig>| -> Result<Option<JudgeConfig>> {
            let Some(raw) = prof_judge else {
                return Ok(None);
            };
            let mut j = raw.clone();
            if j.default_margin.is_none() {
                j.default_margin = top_margin;
            }
            if j.tag_threshold.is_none() {
                j.tag_threshold = top_tag;
            }
            if j.include_tentative.is_none() {
                j.include_tentative = top_include_tentative;
            }
            if j.min_tentative_p.is_none() {
                j.min_tentative_p = top_min_tentative_p;
            }
            if j.corroboration_alpha.is_none() {
                j.corroboration_alpha = top_alpha;
            }
            expand_env_strict(&mut j.api_key)?;
            Ok(Some(j))
        };

        let fallback_res = match self.effective_fallback_profile() {
            Some(fb_name) => {
                let fb_prof = self.profiles.get(fb_name).ok_or_else(|| {
                    Error::Config(format!(
                        "unknown fallback_profile '{fb_name}' (available: {:?})",
                        self.available_profiles()
                    ))
                })?;
                resolve_leg(fb_prof.judge.as_ref())
            }
            None => Ok(None),
        };

        match resolve_leg(active_prof.judge.as_ref()) {
            Ok(primary) => {
                let fallback = match fallback_res {
                    Ok(fb) => fb,
                    Err(e) => {
                        eprintln!("epistia: fallback judge profile ignored ({e})");
                        None
                    }
                };
                Ok((primary, fallback))
            }
            Err(primary_err) => {
                if let Ok(Some(fb)) = fallback_res {
                    eprintln!(
                        "epistia: primary judge profile '{active_name}' unusable ({primary_err}); using fallback '{}'",
                        fb.model
                    );
                    Ok((Some(fb), None))
                } else {
                    Err(primary_err)
                }
            }
        }
    }

    /// Resolve `(primary_llm_cfg, fallback_llm_cfg, cooldown)` honoring `profile:` / `fallback_profile:`.
    /// Missing `${ENV_VAR}` on the primary profile promotes fallback cleanly when configured.
    pub fn resolve_llm_configs(
        &self,
    ) -> Result<(Option<LlmProfileConfig>, Option<LlmProfileConfig>, Duration)> {
        let cooldown = self.fallback_cooldown();
        let Some(active_name) = self.effective_profile() else {
            let mut top = self.llm.clone();
            if let Some(l) = &mut top {
                expand_env_soft(&mut l.api_key);
            }
            return Ok((top, None, cooldown));
        };
        let active_prof = self.profiles.get(active_name).ok_or_else(|| {
            Error::Config(format!(
                "unknown profile '{active_name}' (available: {:?})",
                self.available_profiles()
            ))
        })?;

        let resolve_leg = |prof_llm: Option<&LlmProfileConfig>| -> Result<Option<LlmProfileConfig>> {
            let Some(raw) = prof_llm else {
                return Ok(None);
            };
            let mut l = raw.clone();
            expand_env_strict(&mut l.api_key)?;
            Ok(Some(l))
        };

        let fallback_res = match self.effective_fallback_profile() {
            Some(fb_name) => {
                let fb_prof = self.profiles.get(fb_name).ok_or_else(|| {
                    Error::Config(format!(
                        "unknown fallback_profile '{fb_name}' (available: {:?})",
                        self.available_profiles()
                    ))
                })?;
                resolve_leg(fb_prof.llm.as_ref())
            }
            None => Ok(None),
        };

        match resolve_leg(active_prof.llm.as_ref()) {
            Ok(primary) => {
                let fallback = match fallback_res {
                    Ok(fb) => fb,
                    Err(e) => {
                        eprintln!("epistia: fallback llm profile ignored ({e})");
                        None
                    }
                };
                Ok((primary, fallback, cooldown))
            }
            Err(primary_err) => {
                if let Ok(Some(fb)) = fallback_res {
                    eprintln!(
                        "epistia: primary llm profile '{active_name}' unusable ({primary_err}); using fallback '{}'",
                        fb.model.as_deref().unwrap_or("local")
                    );
                    Ok((Some(fb), None, cooldown))
                } else {
                    Err(primary_err)
                }
            }
        }
    }

    // env overrides can introduce a section the file didn't have
    fn embedder_mut(&mut self) -> &mut EmbedderConfig {
        self.embedder.get_or_insert(EmbedderConfig {
            provider: None,
            base_url: String::new(),
            model: String::new(),
            dim: None,
            api_key: None,
            max_chars: None,
        })
    }

    fn judge_mut(&mut self) -> &mut JudgeConfig {
        self.judge.get_or_insert_with(JudgeConfig::default)
    }

    pub fn build_embedder(&self) -> Result<Option<Box<dyn Embedder>>> {
        let Some(cfg) = &self.embedder else { return Ok(None) };
        if cfg.base_url.is_empty() || cfg.model.is_empty() {
            return Err(Error::Config("embedder: base_url and model are required".into()));
        }
        let dim = cfg.dim.unwrap_or(1024);
        let provider = cfg.provider.as_deref().unwrap_or("ollama");
        let boxed: Box<dyn Embedder> = match provider {
            "ollama" => Box::new(embed::ollama(&cfg.base_url, &cfg.model, dim)),
            "voyage" | "voyageai" => Box::new(embed::voyage(
                &cfg.base_url,
                &cfg.model,
                dim,
                cfg.api_key.clone(),
            )),
            "openai" | "openai_compat" | "gemini" | "openrouter" => Box::new(embed::openai_compat(
                &cfg.base_url,
                &cfg.model,
                dim,
                cfg.api_key.clone(),
            )),
            other => return Err(Error::Config(format!("unknown embedder provider: {other}"))),
        };
        Ok(Some(boxed))
    }

    pub fn build_judge(&self) -> Result<Option<Box<dyn Judge>>> {
        let (primary_cfg, fallback_cfg) = self.resolve_judge_configs()?;
        let Some(p_cfg) = primary_cfg else {
            return Ok(None);
        };
        let primary = build_one_judge(&p_cfg)?;
        if let Some(f_cfg) = fallback_cfg {
            let fallback = build_one_judge(&f_cfg)?;
            Ok(Some(Box::new(FallbackJudge::new(
                std::sync::Arc::from(primary),
                std::sync::Arc::from(fallback),
                self.fallback_cooldown(),
            ))))
        } else {
            Ok(Some(primary))
        }
    }

    /// Build primary and optional fallback judge legs separately alongside their configs
    /// so `Epistia::builder()` can wrap each leg with its own `PersistingJudge` caps cache
    /// and `max_state_bytes` limit before combining them in `FallbackJudge`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn build_judge_legs(
        &self,
    ) -> Result<(
        Option<(Box<dyn Judge>, JudgeConfig)>,
        Option<(Box<dyn Judge>, JudgeConfig)>,
        Duration,
    )> {
        let (primary_cfg, fallback_cfg) = self.resolve_judge_configs()?;
        let p = match primary_cfg {
            Some(c) => Some((build_one_judge(&c)?, c)),
            None => None,
        };
        let f = match fallback_cfg {
            Some(c) => Some((build_one_judge(&c)?, c)),
            None => None,
        };
        Ok((p, f, self.fallback_cooldown()))
    }

    pub fn sqlite_path(&self) -> Option<PathBuf> {
        self.store.sqlite.as_ref().map(PathBuf::from)
    }

    pub fn postgres_url(&self) -> Option<String> {
        self.store
            .postgres
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
    }
}

fn build_one_judge(cfg: &JudgeConfig) -> Result<Box<dyn Judge>> {
    if cfg.base_url.is_empty() || cfg.model.is_empty() {
        return Err(Error::Config("judge: base_url and model are required".into()));
    }
    let provider = cfg
        .provider
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("systemone");
    match provider {
        "systemone" | "jev" | "kev" | "typesafe" => {
            let mut j = judge::systemone(&cfg.base_url, &cfg.model, cfg.api_key.clone());
            if let Some(secs) = cfg.timeout_secs {
                j = j.with_timeout(Duration::from_secs(secs));
            }
            Ok(Box::new(j))
        }
        "gemini" | "google" => {
            let mut j = judge::systemone(&cfg.base_url, &cfg.model, cfg.api_key.clone())
                .with_gemini_mode(true);
            if let Some(secs) = cfg.timeout_secs {
                j = j.with_timeout(Duration::from_secs(secs));
            }
            Ok(Box::new(j))
        }
        other => Err(Error::Config(format!(
            "unknown judge provider '{other}': use 'systemone' (Jev / Kev on Ollama) or 'gemini' (Google gemini-decision-1)"
        ))),
    }
}

fn merge_judge_into(j: &mut JudgeConfig, oj: JudgeConfig) {
    if oj.provider.is_some() { j.provider = oj.provider; }
    if !oj.base_url.is_empty() { j.base_url = oj.base_url; }
    if !oj.model.is_empty() { j.model = oj.model; }
    if oj.api_key.is_some() { j.api_key = oj.api_key; }
    if oj.timeout_secs.is_some() { j.timeout_secs = oj.timeout_secs; }
    if oj.max_state_bytes.is_some() { j.max_state_bytes = oj.max_state_bytes; }
    if oj.default_margin.is_some() { j.default_margin = oj.default_margin; }
    if oj.tag_threshold.is_some() { j.tag_threshold = oj.tag_threshold; }
    if oj.include_tentative.is_some() { j.include_tentative = oj.include_tentative; }
    if oj.min_tentative_p.is_some() { j.min_tentative_p = oj.min_tentative_p; }
    if oj.corroboration_alpha.is_some() { j.corroboration_alpha = oj.corroboration_alpha; }
}

fn merge_llm_into(l: &mut LlmProfileConfig, ol: LlmProfileConfig) {
    if ol.provider.is_some() { l.provider = ol.provider; }
    if ol.base_url.is_some() { l.base_url = ol.base_url; }
    if ol.model.is_some() { l.model = ol.model; }
    if ol.api_key.is_some() { l.api_key = ol.api_key; }
    if ol.max_tokens.is_some() { l.max_tokens = ol.max_tokens; }
    if ol.enable_thinking.is_some() { l.enable_thinking = ol.enable_thinking; }
    if ol.timeout_secs.is_some() { l.timeout_secs = ol.timeout_secs; }
}

fn expand_env_strict(v: &mut Option<String>) -> Result<()> {
    if let Some(s) = v {
        if s.starts_with("${") && s.ends_with('}') {
            let name = &s[2..s.len() - 1];
            *s = std::env::var(name)
                .map_err(|_| Error::Config(format!("env reference ${{{name}}} is not set")))?;
        }
    }
    Ok(())
}

fn expand_env_soft(v: &mut Option<String>) {
    if let Some(s) = v.clone() {
        if let Some(name) = s.strip_prefix("${").and_then(|x| x.strip_suffix('}')) {
            *v = std::env::var(name).ok().filter(|val| !val.trim().is_empty());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOML: &str = r#"
[store]
sqlite = "./file.db"
namespace = "from-file"

[embedder]
base_url = "http://file:11434"
model = "file-model"
dim = 512

[judge]
base_url = "http://file:11434"
model = "file-judge"
"#;

    #[test]
    fn parses_toml() {
        let cfg: Config = toml::from_str(TOML).unwrap();
        assert_eq!(cfg.store.sqlite.as_deref(), Some("./file.db"));
        assert_eq!(cfg.embedder.as_ref().unwrap().dim, Some(512));
        assert!(cfg.judge.as_ref().unwrap().api_key.is_none());
    }

    #[test]
    fn env_overrides_file() {
        let mut cfg: Config = toml::from_str(TOML).unwrap();
        cfg.apply_env([
            ("EPISTIA_NAMESPACE".into(), "from-env".into()),
            ("EPISTIA_EMBEDDER_MODEL".into(), "env-model".into()),
            ("EPISTIA_JUDGE_TIMEOUT_SECS".into(), "60".into()),
        ]);
        assert_eq!(cfg.store.namespace.as_deref(), Some("from-env"));
        assert_eq!(cfg.store.sqlite.as_deref(), Some("./file.db")); // untouched
        assert_eq!(cfg.embedder.as_ref().unwrap().model, "env-model");
        assert_eq!(cfg.judge.as_ref().unwrap().timeout_secs, Some(60));
    }

    #[test]
    fn env_can_introduce_sections() {
        let mut cfg = Config::default();
        cfg.apply_env([
            ("EPISTIA_JUDGE_BASE_URL".into(), "http://env:11434".into()),
            ("EPISTIA_JUDGE_MODEL".into(), "env-judge".into()),
        ]);
        assert!(cfg.build_judge().unwrap().is_some());
        assert!(cfg.build_embedder().unwrap().is_none());
    }

    #[test]
    fn incomplete_provider_config_errors() {
        let mut cfg = Config::default();
        cfg.apply_env([("EPISTIA_EMBEDDER_MODEL".into(), "m".into())]);
        assert!(matches!(cfg.build_embedder(), Err(Error::Config(_))));
    }

    #[test]
    fn unknown_provider_errors() {
        let mut cfg: Config = toml::from_str(TOML).unwrap();
        cfg.embedder.as_mut().unwrap().provider = Some("carrier-pigeon".into());
        assert!(matches!(cfg.build_embedder(), Err(Error::Config(_))));
    }
}
