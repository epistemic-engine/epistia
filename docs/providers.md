# Supported Providers & Configuration Guide

Epistia separates AI providers into **three independent roles** — **Embedder**, **Judge** (calibrated decision model), and **LLM** (generative text). You can mix and match local servers and cloud APIs freely, or run **completely offline** with zero providers configured.

You can configure all providers either visually in **Epistia Studio** (`epistia-view <db> --allow-debug` → **Settings** tab, with live connection testing and model discovery) or declaratively in `<db>.yaml` / `default.yaml` (see **[YAML Configuration Reference](./configuration.md)** for the full schema, merge precedence, and all fields).

---

## 1. Supported Providers at a Glance

### A. Embedders (Hybrid Vector Search & Semantic Deduplication)
| Provider | YAML `embedder.provider` | Base URL | Example Models & Typical Dim | Notes |
|---|---|---|---|---|
| **Ollama (Local)** | `ollama` | `http://127.0.0.1:11434` | `qwen3-embedding:4b` (`1024`), `bge-m3` (`1024`), `nomic-embed-text` (`768`) | Zero API key, 100% local |
| **OpenAI** | `openai` | `https://api.openai.com/v1` | `text-embedding-3-small` (`1536`), `text-embedding-3-large` (`3072`) | Industry baseline |
| **Google Gemini** | `openai` *(or `gemini`)* | `https://generativelanguage.googleapis.com/v1beta/openai` | `gemini-embedding-001` (`768` or `3072`) | **Free developer tier** via [Google AI Studio](https://aistudio.google.com) |
| **OpenRouter** | `openai` *(or `openrouter`)* | `https://openrouter.ai/api/v1` | `qwen/qwen3-embedding-4b` (`1024`), `openai/text-embedding-3-small` (`1536`), `baai/bge-m3` (`1024`) | One key for multiple providers; auto-discovered via `/api/v1/embeddings/models` |
| **Voyage AI** *(Anthropic partner)* | `voyage` | `https://api.voyageai.com/v1` | `voyage-3.5` (`1024`), `voyage-3-large` (`1024`) | Automatically sends `output_dimension` (Anthropic's officially recommended embeddings) |
| **Self-hosted OpenAI-compat** | `openai` | `http://127.0.0.1:8080/v1` | vLLM, llama.cpp server, HuggingFace TEI, LM Studio, LiteLLM | Any server speaking `/v1/embeddings` |

> **Important:** Once vectors are written to a database, Epistia locks `(model, dim)` in `meta` so incompatible embedding spaces can never silently corrupt search results.

---

### B. Calibrated Decision Models — The Epistemic Judge
Epistia intentionally uses **single-forward-pass decision models (`0` generated output tokens)** as its Judge rather than prompting chat LLMs to output JSON probabilities (which is far slower and uncalibrated).

| Deployment | YAML `judge.provider` | Base URL | Example Model | Notes |
|---|---|---|---|---|
| **Google Gemini Decisions API** | `gemini` | `https://generativelanguage.googleapis.com/v1beta/decisions` | **`gemini-decision-1`** | **Free developer tier** via Google AI Studio; ~200ms latency, 262k context, `0` output tokens |
| **Local Open-Weights (Ollama)** | `systemone` *(or `kev`)* | `http://127.0.0.1:11434` | `kev:9b-nvfp4` *(open-weights HuggingFace model)* | 100% local, zero API costs, fast single-pass calibration |
| **Hosted Cloud (OpenRouter / System One)** | `systemone` *(or `jev`)* | `https://openrouter.ai/api/alpha/decisions` | `typesafe/jev-1.14` *(System One's Jev)* | Hosted via `${OPENROUTER_API_KEY}` |

*(Running without a Judge? Epistia still runs cleanly as a full graph + hybrid search + SQL + App State engine; you only need a decision model for automated entailment verification, contradiction checking, and calibrated reasoning.)*

---

### C. Generative LLMs (Document Extraction, Query Routing, Narration & Summaries)
Generative LLMs are **never** the source of epistemic truth in Epistia — they are only used when extracting entities/relations from documents (`epistia-ingest`), routing free-text questions or narrating results (`epistia-ask`), or drafting community summaries.

| Provider | YAML `llm.provider` | Base URL | Example Models |
|---|---|---|---|
| **Ollama / llama.cpp / vLLM / LM Studio** | `openai` *(default)* | `http://127.0.0.1:11434` | `qwen3:8b`, `llama3.3`, `mistral-small` |
| **OpenAI** | `openai` | `https://api.openai.com/v1` | `gpt-4.1-mini`, `gpt-4o-mini` |
| **Google Gemini** | `openai` | `https://generativelanguage.googleapis.com/v1beta/openai` | `gemini-3.5-flash-lite`, `gemini-3.5-flash` |
| **Anthropic Claude (Native)** | `anthropic` | `https://api.anthropic.com` | `claude-sonnet-4-5`, `claude-haiku-4-5` |
| **OpenRouter (All-in-One)** | `openai` | `https://openrouter.ai/api/v1` | `anthropic/claude-sonnet-4.5`, `google/gemini-2.5-flash`, `openai/gpt-4.1-mini`, `deepseek/deepseek-chat` |
| **DeepSeek / Groq / Mistral / Fireworks / Together** | `openai` | Provider's `/v1` URL | Any OpenAI-compatible chat model |

> **Anthropic Native vs. OpenRouter:** Epistia natively supports Anthropic's `/v1/messages` protocol (`x-api-key` + `anthropic-version`, auto-detected whenever `provider: anthropic` or `base_url` contains `api.anthropic.com`). Because Anthropic does not offer its own embeddings, pair direct Claude with **Voyage AI**, **Ollama**, or **Gemini** embeddings — or use **OpenRouter** with a single API key for everything.

---

## 2. Copy-Paste Recipes (`<db>.yaml` or `default.yaml`)

> **Never commit literal API keys.** Always use `${ENV_VAR}` references in YAML files; Epistia expands them at runtime and never echoes literal keys in Studio UI or API responses.

### Recipe 1 — 100% Local & Private (Ollama + Open-Weights Kev)
No cloud accounts, no API keys, zero ongoing costs:

```yaml
embedder:
  provider: ollama
  base_url: http://127.0.0.1:11434
  model: qwen3-embedding:4b
  dim: 1024

judge:
  provider: systemone
  base_url: http://127.0.0.1:11434
  model: kev:9b-nvfp4
  default_margin: 0.20

llm:
  provider: openai
  base_url: http://127.0.0.1:11434
  model: qwen3:8b
```

### Recipe 2 — Google Gemini All-in-One (Free AI Studio Tier, 1 Single Key!)
Want to run the **entire Epistia stack** (Embeddings + Calibrated Decision Judge + Fast LLM) with **one single free key** and zero local GPU? Create a key at [Google AI Studio](https://aistudio.google.com) (`export GEMINI_API_KEY=...`):

```yaml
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

> **Google Subscription & Privacy Note:** Consumer subscriptions (such as Google One AI Pro/Ultra) do **not** include Gemini API credits — the API uses a separate Google AI Studio billing profile. However, AI Studio offers a generous **free developer tier** (no credit card required) with rate limits. Note that inputs on the free tier may be used to improve Google products; use a paid tier or local Ollama for confidential data.

### Recipe 3 — OpenRouter All-in-One (Single Key: Qwen3-Embedding-4B + Jev 1.14 + DeepSeek)
Easiest cloud setup if you want **one API key** (`export OPENROUTER_API_KEY=...`) for embeddings, System One's **Jev**, and a fast/low-cost generative LLM:

```yaml
store:
  namespace: my-project

embedder:
  provider: openai                      # or "openrouter"
  base_url: https://openrouter.ai/api/v1
  model: qwen/qwen3-embedding-4b        # 1024-dim MRL (native 2560)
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

### Recipe 4 — Native Anthropic Claude + Voyage AI + System One Jev
Direct Anthropic `/v1/messages` paired with Anthropic's recommended Voyage AI embeddings:

```yaml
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
```

### Recipe 5 — Hybrid Cloud + Automatic Local Fallback (`profiles:`)
Use fast cloud models during normal work and automatically fail over to local Ollama + Kev if offline or rate-limited (note: `embedder:` stays fixed per database so vectors remain in one consistent space):

```yaml
embedder:
  provider: ollama
  base_url: http://127.0.0.1:11434
  model: qwen3-embedding:4b
  dim: 1024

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
      provider: anthropic
      base_url: https://api.anthropic.com
      model: claude-sonnet-4-5
      api_key: ${ANTHROPIC_API_KEY}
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

## 3. Environment Variable Overrides

Every YAML setting can also be overridden via environment variables:

- **Storage:** `EPISTIA_SQLITE`, `EPISTIA_POSTGRES`, `EPISTIA_NAMESPACE`, `EPISTIA_DB_DIR`
- **Embedder:** `EPISTIA_EMBEDDER_PROVIDER`, `EPISTIA_EMBEDDER_BASE_URL`, `EPISTIA_EMBEDDER_MODEL`, `EPISTIA_EMBEDDER_DIM`, `EPISTIA_EMBEDDER_API_KEY`, `EPISTIA_EMBEDDER_MAX_CHARS`
- **Judge:** `EPISTIA_JUDGE_PROVIDER`, `EPISTIA_JUDGE_BASE_URL`, `EPISTIA_JUDGE_MODEL`, `EPISTIA_JUDGE_API_KEY`, `EPISTIA_JUDGE_TIMEOUT_SECS`, `EPISTIA_JUDGE_DEFAULT_MARGIN`, `EPISTIA_CORROBORATION_ALPHA`
- **LLM:** `EPISTIA_LLM_PROVIDER`, `EPISTIA_LLM_BASE_URL`, `EPISTIA_LLM_MODEL`, `EPISTIA_LLM_API_KEY`
- **Profiles:** `EPISTIA_PROFILE`, `EPISTIA_FALLBACK_PROFILE`, `EPISTIA_FALLBACK_COOLDOWN_SECS`
