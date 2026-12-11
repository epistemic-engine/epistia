# YAML Configuration Reference (for Humans & AI Agents)

Epistia uses plain, human- and agent-editable YAML files so every database travels cleanly with its own provider settings, confidence thresholds, and profiles.

You can edit these YAML files directly in any editor, generate them from an AI coding agent, or manage them visually in **Epistia Studio** (`epistia-view <db> --allow-debug` → **Settings** tab, which writes YAML atomically and hot-reloads without restarting).

---

## 1. Where Config Files Live & Merge Order

Epistia merges configuration from lowest to highest priority:

| Priority | Source | Purpose |
|---|---|---|
| **1 (lowest)** | `./epistia.yaml` *(or `./epistia.toml`)* | Process-level defaults in the current working directory |
| **2** | `<db-dir>/default.yaml` | Shared defaults inherited by all databases inside `--db-dir` (e.g. `~/.epistia/default.yaml`) |
| **3** | `<path/to/my.db>.yaml` | **Traveling sidecar** for one specific database (e.g. `project.db.yaml` next to `project.db`) |
| **4** | `EPISTIA_*` environment variables | Runtime overrides in shells, containers, systemd, or CI |
| **5 (highest)** | Explicit Rust `Epistia::builder()` calls | Programmatic overrides in host applications |

**Merge rules (important when editing a sidecar):**
- Sidecar files **only need to specify what differs** from `default.yaml`. For example, a strict project sidecar can set just `store.namespace` and `judge.default_margin: 0.30` while inheriting `embedder`, `judge.base_url`, and `llm` from `default.yaml`.
- Named `profiles:` merge per profile key (`cloud`, `local`, etc.) rather than wiping unrelated profiles.
- To explicitly disable an inherited `fallback_profile` on a private/local-only database, set `fallback_profile: "none"`.

---

## 2. Complete Annotated YAML Schema

Every field below matches Epistia's exact Rust `Config` schema (`epistia/src/config.rs`). All sections are optional — omit any provider you don't need.

```yaml
# ── 1. Storage Backend & Default Namespace ─────────────────────────────────────
store:
  sqlite: ./knowledge.db                # Path to SQLite file (or ":memory:")
  postgres: ${EPISTIA_POSTGRES}         # Optional PostgreSQL 17 + pgvector DSN (requires --features postgres)
                                        # Supports ${ENV_VAR} expansion; takes precedence over sqlite when set
  namespace: default                    # Default graph namespace inside this database

# ── 2. Embedder (Optional — required only for semantic / hybrid recall & dedup)
# NOTE: Embedder stays top-level (never inside profiles:) because a database's
#       vector index is permanently bound to one (model, dim) pair.
embedder:
  provider: ollama                      # "ollama" (default) | "openai" | "gemini" | "openrouter" | "voyage"
  base_url: http://127.0.0.1:11434      # Endpoint URL (see docs/providers.md for exact provider URLs)
  model: qwen3-embedding:4b             # Embedding model identifier
  dim: 1024                             # Vector dimension (default: 1024; locked in DB meta on first write)
  api_key: ${OPENAI_API_KEY}            # Optional; always use ${ENV_VAR} — never hardcode literal secrets
  max_chars: 12000                      # Optional UTF-8 character cap before embedding (0 disables; default 12000)

# ── 3. Epistemic Judge (Optional — calibrated single-forward-pass decision model)
# Uses 0 generated output tokens (Google gemini-decision-1, System One Jev, or open Kev on Ollama).
judge:
  provider: systemone                   # "systemone" (Jev / Kev on Ollama) | "gemini" (Google gemini-decision-1)
  base_url: http://127.0.0.1:11434      # Ollama (Kev), https://generativelanguage.googleapis.com/v1beta/decisions (Gemini),
                                        # or https://openrouter.ai/api/alpha/decisions (System One Jev)
  model: kev:9b-nvfp4                   # e.g. "kev:9b-nvfp4", "gemini-decision-1", or "typesafe/jev-1.14"
  api_key: ${OPENROUTER_API_KEY}        # Required for hosted APIs; omit for local Ollama
  timeout_secs: 180                     # HTTP timeout in seconds
  max_state_bytes: 49152                # Optional runtime cap on serialized JSON state bytes (useful on smaller GPUs)
  default_margin: 0.20                  # Confidence gate margin (0.0..=0.5, default 0.20; use 0.30 for strict domains)
  tag_threshold: 0.85                   # Relation tag assignment threshold (0.50..=0.99, default 0.85)
  include_tentative: true               # Include borderline proposed edges damped in traversal (default true; false = strict)
  min_tentative_p: 0.50                 # Minimum probability for tentative edges (0.30..=0.95, default 0.50)
  corroboration_alpha: 0.70             # Damping factor for multi-source log-odds corroboration (0.0..=1.0, default 0.70)

# ── 4. Generative LLM (Optional — document extraction, ask router, narration, summaries)
llm:
  provider: openai                      # "openai" (default: OpenAI, Gemini, OpenRouter, Ollama, DeepSeek, Groq, vLLM)
                                        # or "anthropic" (native Anthropic /v1/messages; auto-detected on api.anthropic.com)
  base_url: http://127.0.0.1:11434      # Base URL (automatically handles /v1, /api/v1, /v1beta/openai, /v1/messages)
  model: qwen3:8b                       # Chat model name
  api_key: ${OPENROUTER_API_KEY}        # Optional; always use ${ENV_VAR}
  max_tokens: 8192                      # Max output tokens (default 8192 for ingest, 1024 for ask)
  enable_thinking: false                # Only sent to local servers (api_key unset) that support chat_template_kwargs
  timeout_secs: 300                     # HTTP timeout in seconds (default 300 for ingest, 120 for ask)

# ── 5. Optional Hybrid Profiles & Automatic Failover ───────────────────────────
profile: cloud                          # Active profile key from `profiles:` (overridable via EPISTIA_PROFILE / --profile)
fallback_profile: local                 # Automatic fallback profile on 401/403/408/429/5xx or network error ("none" disables)
fallback_cooldown_secs: 300             # Circuit-breaker cooldown before retrying primary profile (default 60)

profiles:
  cloud:
    judge:
      provider: systemone
      base_url: https://openrouter.ai/api/alpha/decisions
      model: typesafe/jev-1.14
      api_key: ${OPENROUTER_API_KEY}
      timeout_secs: 60
    llm:
      provider: openai
      base_url: https://openrouter.ai/api/v1
      model: anthropic/claude-sonnet-4.5
      api_key: ${OPENROUTER_API_KEY}
      timeout_secs: 120
  local:
    judge:
      provider: systemone
      base_url: http://127.0.0.1:11434
      model: kev:9b-nvfp4
      timeout_secs: 180
    llm:
      provider: openai
      base_url: http://127.0.0.1:11434
      model: qwen3:8b
      timeout_secs: 300
```

---

## 3. Rules & Pitfalls (Especially for AI Agents Editing YAML)

1. **NEVER change `embedder.model` or `embedder.dim` on a database that already has vectors.**
   Epistia enforces an embedder identity guard in `meta`. Changing `model` or `dim` causes an immediate `EmbedderMismatch` error on open so incompatible vector spaces never silently corrupt search.
2. **ALWAYS use `${ENV_VAR}` for secrets and database credentials.**
   - Top-level `store.postgres`, `embedder.api_key`, and `judge.api_key` expand strictly (if the env var is missing, startup fails loudly).
   - `profiles.<name>.*.api_key` expands **lazily**: if a cloud profile's `${OPENROUTER_API_KEY}` is unset *and* a `fallback_profile` (like `local`) is configured, Epistia logs a notice and smoothly promotes the fallback profile instead of crashing!
3. **Domain epistemic tuning belongs in top-level `judge:`.**
   Settings like `default_margin`, `tag_threshold`, `include_tentative`, `min_tentative_p`, and `corroboration_alpha` set on top-level `judge:` automatically carry into any active `profile:` unless that profile explicitly overrides them.
4. **Never write `provider: openai` under `judge:`.**
   Epistia's Judge requires a calibrated single-forward-pass decision model (`provider: systemone` for System One **Jev** / local **Kev** on Ollama, or `provider: gemini` for Google **`gemini-decision-1`**). Chat LLMs go under `llm:`, never under `judge:`.
5. **Exact URL rules:**
   - **Ollama (Embedder & Judge):** `http://127.0.0.1:11434` (no `/v1`).
   - **OpenAI:** `https://api.openai.com/v1`
   - **Google Gemini (Embedder & LLM):** `https://generativelanguage.googleapis.com/v1beta/openai`
   - **Google Gemini Decisions (Judge):** `https://generativelanguage.googleapis.com/v1beta/decisions` with `provider: gemini`
   - **Anthropic Native (LLM):** `https://api.anthropic.com` with `provider: anthropic`
   - **Voyage AI (Embedder):** `https://api.voyageai.com/v1` with `provider: voyage`
   - **OpenRouter (Embedder & LLM):** `https://openrouter.ai/api/v1`
   - **OpenRouter Decisions (System One Jev Judge):** `https://openrouter.ai/api/alpha/decisions`

---

## 4. Seven Complete Copy-Paste Examples

### Example 1 — Pure Offline (Zero External Servers)
Full knowledge graph, FTS5 full-text search, bi-temporal edges, overlay layers, `node.props` SQL queries, and `epistia::app` (Documents, Threads, Audit Undo/Redo):

```yaml
store:
  namespace: my-project
```

### Example 2 — 100% Local & Free (Ollama + Open-Weights Kev)
```yaml
store:
  namespace: my-project

embedder:
  provider: ollama
  base_url: http://127.0.0.1:11434
  model: qwen3-embedding:4b
  dim: 1024

judge:
  provider: systemone
  base_url: http://127.0.0.1:11434
  model: kev:9b-nvfp4
  timeout_secs: 180
  default_margin: 0.20

llm:
  provider: openai
  base_url: http://127.0.0.1:11434
  model: qwen3:8b
  max_tokens: 8192
  timeout_secs: 300
```

### Example 3 — Google Gemini All-in-One (Free AI Studio Tier, Single Key!)
Export `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com) (free developer tier, no credit card):

```yaml
store:
  namespace: my-project

embedder:
  provider: openai
  base_url: https://generativelanguage.googleapis.com/v1beta/openai
  model: gemini-embedding-001
  dim: 768
  api_key: ${GEMINI_API_KEY}

judge:
  provider: gemini
  base_url: https://generativelanguage.googleapis.com/v1beta/decisions
  model: gemini-decision-1
  api_key: ${GEMINI_API_KEY}
  default_margin: 0.20

llm:
  provider: openai
  base_url: https://generativelanguage.googleapis.com/v1beta/openai
  model: gemini-3.5-flash-lite
  api_key: ${GEMINI_API_KEY}
```

### Example 4 — OpenRouter All-in-One (Single `${OPENROUTER_API_KEY}`: Qwen3-4B + Jev 1.14 + DeepSeek)
```yaml
store:
  namespace: my-project

embedder:
  provider: openai                      # or "openrouter" (uses /api/v1/embeddings)
  base_url: https://openrouter.ai/api/v1
  model: qwen/qwen3-embedding-4b        # 1024-dim MRL (native 2560; Epistia also auto-truncates & L2-normalizes)
  dim: 1024
  api_key: ${OPENROUTER_API_KEY}

judge:
  provider: systemone
  base_url: https://openrouter.ai/api/alpha/decisions
  model: typesafe/jev-1.14
  api_key: ${OPENROUTER_API_KEY}
  timeout_secs: 60
  default_margin: 0.20

llm:
  provider: openai
  base_url: https://openrouter.ai/api/v1
  model: deepseek/deepseek-chat         # or anthropic/claude-sonnet-4.5, google/gemini-2.5-flash, openai/gpt-4.1-mini
  api_key: ${OPENROUTER_API_KEY}
  max_tokens: 8192
  timeout_secs: 120
```

### Example 5 — Native Anthropic Claude + Voyage AI + System One Jev
```yaml
store:
  namespace: my-project

embedder:
  provider: voyage
  base_url: https://api.voyageai.com/v1
  model: voyage-3.5
  dim: 1024
  api_key: ${VOYAGE_API_KEY}

judge:
  provider: systemone
  base_url: https://openrouter.ai/api/alpha/decisions
  model: typesafe/jev-1.14
  api_key: ${OPENROUTER_API_KEY}
  default_margin: 0.20

llm:
  provider: anthropic
  base_url: https://api.anthropic.com
  model: claude-sonnet-4-5
  api_key: ${ANTHROPIC_API_KEY}
  max_tokens: 8192
  timeout_secs: 120
```

### Example 6 — Minimal Strict-Domain Sidecar (Inherits Providers from `default.yaml`)
When using `--db-dir ~/.epistia` with a shared `~/.epistia/default.yaml`, a high-precision database (e.g. infrastructure or compliance) only needs a tiny override file:

```yaml
# ~/.epistia/production-infra.db.yaml
store:
  namespace: production-infra

judge:
  default_margin: 0.30                  # Require >= 0.80 probability to confirm (stricter than 0.20)
  include_tentative: false              # Exclude borderline proposed edges from traversal & answers

# Keep sensitive data strictly on the local profile (disable inherited cloud fallback)
profile: local
fallback_profile: "none"
```

### Example 7 — PostgreSQL 17 + `pgvector` Multi-User Server + Hybrid Cloud/Local Failover
Requires binaries built with `--features postgres`:

```yaml
store:
  postgres: ${EPISTIA_POSTGRES}         # e.g. postgres://epistia:secret@db.internal:5432/epistia
  namespace: shared-team

embedder:
  provider: openai
  base_url: https://api.openai.com/v1
  model: text-embedding-3-small
  dim: 1536
  api_key: ${OPENAI_API_KEY}

judge:
  default_margin: 0.20
  corroboration_alpha: 0.70

profile: cloud
fallback_profile: local
fallback_cooldown_secs: 300

profiles:
  cloud:
    judge:
      provider: systemone
      base_url: https://openrouter.ai/api/alpha/decisions
      model: typesafe/jev-1.14
      api_key: ${OPENROUTER_API_KEY}
    llm:
      provider: openai
      base_url: https://api.openai.com/v1
      model: gpt-4.1-mini
      api_key: ${OPENAI_API_KEY}
  local:
    judge:
      provider: systemone
      base_url: http://127.0.0.1:11434
      model: kev:9b-nvfp4
    llm:
      provider: openai
      base_url: http://127.0.0.1:11434
      model: qwen3:8b
```

---

## 5. Complete Environment Variable Reference

| Variable | Overrides YAML Field | Notes |
|---|---|---|
| `EPISTIA_SQLITE` | `store.sqlite` | SQLite file path or `:memory:` |
| `EPISTIA_POSTGRES` | `store.postgres` | PostgreSQL DSN (requires `--features postgres`) |
| `EPISTIA_NAMESPACE` | `store.namespace` | Active graph namespace |
| `EPISTIA_DB_DIR` | *(CLI `--db-dir`)* | Managed directory of `.db` files for `epistia-mcp` |
| `EPISTIA_EMBEDDER_PROVIDER` | `embedder.provider` | `ollama`, `openai`, `gemini`, `openrouter`, `voyage` |
| `EPISTIA_EMBEDDER_BASE_URL` | `embedder.base_url` | Embedder endpoint URL |
| `EPISTIA_EMBEDDER_MODEL` | `embedder.model` | Embedding model name |
| `EPISTIA_EMBEDDER_DIM` | `embedder.dim` | Integer vector dimension |
| `EPISTIA_EMBEDDER_API_KEY` | `embedder.api_key` | Literal key (prefer YAML `${ENV_VAR}` + shell env) |
| `EPISTIA_EMBEDDER_MAX_CHARS` | `embedder.max_chars` | UTF-8 character cap (`0` disables) |
| `EPISTIA_JUDGE_PROVIDER` | `judge.provider` | `systemone` (aliases: `jev`, `kev`, `typesafe`) |
| `EPISTIA_JUDGE_BASE_URL` | `judge.base_url` | Decision model endpoint URL |
| `EPISTIA_JUDGE_MODEL` | `judge.model` | Decision model name |
| `EPISTIA_JUDGE_API_KEY` | `judge.api_key` | API key for hosted decision model |
| `EPISTIA_JUDGE_TIMEOUT_SECS` | `judge.timeout_secs` | Judge request timeout in seconds |
| `EPISTIA_JUDGE_MAX_STATE_BYTES` | `judge.max_state_bytes` | Runtime cap on JSON state payload bytes |
| `EPISTIA_JUDGE_DEFAULT_MARGIN` | `judge.default_margin` | Clamped `0.0..=0.5` |
| `EPISTIA_TAG_THRESHOLD` | `judge.tag_threshold` | Clamped `0.50..=0.99` |
| `EPISTIA_INCLUDE_TENTATIVE` | `judge.include_tentative` | `true`/`false`/`1`/`0` |
| `EPISTIA_MIN_TENTATIVE_P` | `judge.min_tentative_p` | Clamped `0.30..=0.95` |
| `EPISTIA_CORROBORATION_ALPHA` | `judge.corroboration_alpha` | Clamped `0.0..=1.0` |
| `EPISTIA_LLM_PROVIDER` | `llm.provider` | `openai` or `anthropic` |
| `EPISTIA_LLM_BASE_URL` | `llm.base_url` | Generative LLM base URL |
| `EPISTIA_LLM_MODEL` | `llm.model` | Generative LLM model name |
| `EPISTIA_LLM_API_KEY` | `llm.api_key` | Generative LLM API key |
| `EPISTIA_PROFILE` | `profile` | Active hybrid profile name |
| `EPISTIA_FALLBACK_PROFILE` | `fallback_profile` | Fallback profile name (`none` disables) |
| `EPISTIA_FALLBACK_COOLDOWN_SECS` | `fallback_cooldown_secs` | Circuit-breaker cooldown in seconds |
| `EPISTIA_VIEW_TOKEN` | *(CLI `--token`)* | Required bearer token for non-localhost `epistia-view` binds |
| `EPISTIA_DOCLING_URL` | *(CLI `--docling-url`)* | Docling Serve URL (default `http://127.0.0.1:5001`) |
