<script>
  import { api, apiPost } from './api.js'

  let { allowDebug = false, activeDb = '', onReloaded = null } = $props()

  let loading = $state(false)
  let saving = $state(false)
  let error = $state('')
  let notice = $state('')
  let warning = $state('')
  let rawPayload = $state(null)

  let target = $state('sidecar') // 'sidecar' | 'default'
  let namespace = $state('')
  let postgresDsn = $state('')
  let postgresConfigured = $state(false)
  let clearPostgres = $state(false)
  let postgresTest = $state(null)
  let postgresTesting = $state(false)

  // Embedder fields
  let embEnabled = $state(false)
  let embProvider = $state('ollama')
  let embBaseUrl = $state('http://127.0.0.1:11434')
  let embModel = $state('qwen3-embedding:4b')
  let embDim = $state(1024)
  let embMaxChars = $state(12000)
  let embApiKey = $state('')
  let embKeyConfigured = $state(false)
  let embClearKey = $state(false)
  let embModels = $state([])
  let embTest = $state(null)
  let embTesting = $state(false)

  // Judge fields
  let jdgEnabled = $state(false)
  let jdgProvider = $state('systemone')
  let jdgBaseUrl = $state('http://127.0.0.1:11434')
  let jdgModel = $state('kev:9b-nvfp4')
  let jdgApiKey = $state('')
  let jdgKeyConfigured = $state(false)
  let jdgClearKey = $state(false)
  let jdgTimeout = $state(180)
  let jdgMargin = $state(0.20)
  let jdgMinTentative = $state(0.50)
  let jdgAlpha = $state(0.70)
  let jdgIncludeTentative = $state(true)
  let jdgModels = $state([])
  let jdgTest = $state(null)
  let jdgTesting = $state(false)

  // LLM fields
  let llmEnabled = $state(false)
  let llmProvider = $state('openai')
  let llmBaseUrl = $state('http://127.0.0.1:11434')
  let llmModel = $state('qwen3:8b')
  let llmApiKey = $state('')
  let llmKeyConfigured = $state(false)
  let llmClearKey = $state(false)
  let llmMaxTokens = $state(8192)
  let llmTimeout = $state(300)
  let llmThinking = $state(false)
  let llmModels = $state([])
  let llmTest = $state(null)
  let llmTesting = $state(false)

  // Profiles & Docling
  let profile = $state('')
  let fallbackProfile = $state('')
  let cooldownSecs = $state(300)
  let availableProfiles = $state([])
  let doclingUrl = $state('http://127.0.0.1:5001')
  let doclingTest = $state(null)
  let doclingTesting = $state(false)

  function hydrateFrom(cfg) {
    if (!cfg) return
    namespace = cfg.store?.namespace ?? ''
    postgresDsn = cfg.store?.postgres ?? ''
    postgresConfigured = Boolean(cfg.store?.postgres_configured)
    clearPostgres = false

    const e = cfg.embedder
    embEnabled = Boolean(e?.enabled)
    embProvider = e?.provider || 'ollama'
    embBaseUrl = e?.base_url || 'http://127.0.0.1:11434'
    embModel = e?.model || 'qwen3-embedding:4b'
    embDim = e?.dim ?? 1024
    embMaxChars = e?.max_chars ?? 12000
    embApiKey = e?.api_key || ''
    embKeyConfigured = Boolean(e?.api_key_configured)
    embClearKey = false

    const j = cfg.judge
    jdgEnabled = Boolean(j?.enabled)
    jdgProvider = j?.provider || 'systemone'
    jdgBaseUrl = j?.base_url || 'http://127.0.0.1:11434'
    jdgModel = j?.model || 'kev:9b-nvfp4'
    jdgApiKey = j?.api_key || ''
    jdgKeyConfigured = Boolean(j?.api_key_configured)
    jdgClearKey = false
    const roundDec = (v, fb) => {
      const n = Number(v)
      return Number.isFinite(n) ? Math.round(n * 10000) / 10000 : fb
    }
    jdgTimeout = j?.timeout_secs ?? 180
    jdgMargin = roundDec(j?.default_margin, 0.2)
    jdgMinTentative = roundDec(j?.min_tentative_p, 0.5)
    jdgAlpha = roundDec(j?.corroboration_alpha, 0.7)
    jdgIncludeTentative = j?.include_tentative ?? true

    const l = cfg.llm
    llmEnabled = Boolean(l?.enabled)
    llmProvider = l?.provider || 'openai'
    llmBaseUrl = l?.base_url || 'http://127.0.0.1:11434'
    llmModel = l?.model || 'qwen3:8b'
    llmApiKey = l?.api_key || ''
    llmKeyConfigured = Boolean(l?.api_key_configured)
    llmClearKey = false
    llmMaxTokens = l?.max_tokens ?? 8192
    llmTimeout = l?.timeout_secs ?? 300
    llmThinking = Boolean(l?.enable_thinking)

    profile = cfg.profile || ''
    fallbackProfile = cfg.fallback_profile || ''
    cooldownSecs = cfg.fallback_cooldown_secs ?? 300
    availableProfiles = cfg.profiles ?? []
  }

  async function loadConfig() {
    loading = true
    error = ''
    try {
      const res = await api('config')
      rawPayload = res
      doclingUrl = res.docling_url || 'http://127.0.0.1:5001'
      if (!res.can_save_sidecar && res.can_save_default) {
        target = 'default'
      }
      hydrateFrom(res.effective)
    } catch (e) {
      error = String(e.message || e)
    }
    loading = false
  }

  function applyPreset(name) {
    notice = ''
    warning = ''
    if (name === 'kev') {
      embEnabled = true
      embProvider = 'ollama'
      embBaseUrl = 'http://127.0.0.1:11434'
      embModel = 'qwen3-embedding:4b'
      embDim = 1024
      embApiKey = ''
      jdgEnabled = true
      jdgProvider = 'systemone'
      jdgBaseUrl = 'http://127.0.0.1:11434'
      jdgModel = 'kev:9b-nvfp4'
      jdgApiKey = ''
      llmEnabled = true
      llmProvider = 'openai'
      llmBaseUrl = 'http://127.0.0.1:11434'
      llmModel = 'qwen3:8b'
      llmApiKey = ''
      notice = 'Applied Local Ollama + Kev (zero API keys) preset.'
    } else if (name === 'gemini') {
      embEnabled = true
      embProvider = 'openai'
      embBaseUrl = 'https://generativelanguage.googleapis.com/v1beta/openai'
      embModel = 'gemini-embedding-001'
      embDim = 768
      embApiKey = '${GEMINI_API_KEY}'
      jdgEnabled = true
      jdgProvider = 'gemini'
      jdgBaseUrl = 'https://generativelanguage.googleapis.com/v1beta/decisions'
      jdgModel = 'gemini-decision-1'
      jdgApiKey = '${GEMINI_API_KEY}'
      llmEnabled = true
      llmProvider = 'openai'
      llmBaseUrl = 'https://generativelanguage.googleapis.com/v1beta/openai'
      llmModel = 'gemini-3.5-flash-lite'
      llmApiKey = '${GEMINI_API_KEY}'
      notice = 'Applied Google Gemini All-in-One preset (gemini-embedding-001 + gemini-decision-1 + gemini-3.5-flash-lite via ${GEMINI_API_KEY}).'
    } else if (name === 'jev') {
      embEnabled = true
      embProvider = 'openai'
      embBaseUrl = 'https://openrouter.ai/api/v1'
      embModel = 'openai/text-embedding-3-small'
      embDim = 1536
      embApiKey = '${OPENROUTER_API_KEY}'
      jdgEnabled = true
      jdgProvider = 'systemone'
      jdgBaseUrl = 'https://openrouter.ai/api/alpha/decisions'
      jdgModel = 'typesafe/jev-1.14'
      jdgApiKey = '${OPENROUTER_API_KEY}'
      llmEnabled = true
      llmProvider = 'openai'
      llmBaseUrl = 'https://openrouter.ai/api/v1'
      llmModel = 'anthropic/claude-sonnet-4.5'
      llmApiKey = '${OPENROUTER_API_KEY}'
      notice = 'Applied OpenRouter All-in-One preset (Embeddings + System One Jev + Claude via ${OPENROUTER_API_KEY}).'
    } else if (name === 'anthropic') {
      embEnabled = true
      embProvider = 'voyage'
      embBaseUrl = 'https://api.voyageai.com/v1'
      embModel = 'voyage-3.5'
      embDim = 1024
      embApiKey = '${VOYAGE_API_KEY}'
      jdgEnabled = true
      jdgProvider = 'systemone'
      jdgBaseUrl = 'https://openrouter.ai/api/alpha/decisions'
      jdgModel = 'typesafe/jev-1.14'
      jdgApiKey = '${OPENROUTER_API_KEY}'
      llmEnabled = true
      llmProvider = 'anthropic'
      llmBaseUrl = 'https://api.anthropic.com'
      llmModel = 'claude-sonnet-4-5'
      llmApiKey = '${ANTHROPIC_API_KEY}'
      notice = 'Applied Native Anthropic Claude + Voyage AI + System One Jev preset.'
    }
  }

  async function runTest(role) {
    if (!allowDebug) return
    error = ''
    if (role === 'embedder') {
      embTesting = true
      embTest = null
      try {
        const res = await apiPost('config/test', {
          role: 'embedder',
          provider: embProvider,
          base_url: embBaseUrl,
          model: embModel,
          dim: Number(embDim) || 1024,
          api_key: embApiKey || undefined,
        })
        embTest = res
        if (res.discovered_models?.length) embModels = res.discovered_models
        if (res.ok && res.dim_actual) embDim = res.dim_actual
      } catch (e) {
        embTest = { ok: false, message: String(e.message || e) }
      }
      embTesting = false
    } else if (role === 'judge') {
      jdgTesting = true
      jdgTest = null
      try {
        const res = await apiPost('config/test', {
          role: 'judge',
          provider: jdgProvider,
          base_url: jdgBaseUrl,
          model: jdgModel,
          api_key: jdgApiKey || undefined,
        })
        jdgTest = res
        if (res.discovered_models?.length) jdgModels = res.discovered_models
      } catch (e) {
        jdgTest = { ok: false, message: String(e.message || e) }
      }
      jdgTesting = false
    } else if (role === 'llm') {
      llmTesting = true
      llmTest = null
      try {
        const res = await apiPost('config/test', {
          role: 'llm',
          provider: llmProvider,
          base_url: llmBaseUrl,
          model: llmModel,
          api_key: llmApiKey || undefined,
        })
        llmTest = res
        if (res.discovered_models?.length) llmModels = res.discovered_models
      } catch (e) {
        llmTest = { ok: false, message: String(e.message || e) }
      }
      llmTesting = false
    } else if (role === 'docling') {
      doclingTesting = true
      doclingTest = null
      try {
        doclingTest = await apiPost('config/test', {
          role: 'docling',
          base_url: doclingUrl,
        })
      } catch (e) {
        doclingTest = { ok: false, message: String(e.message || e) }
      }
      doclingTesting = false
    } else if (role === 'postgres') {
      postgresTesting = true
      postgresTest = null
      try {
        postgresTest = await apiPost('config/test', {
          role: 'postgres',
          base_url: postgresDsn,
        })
      } catch (e) {
        postgresTest = { ok: false, message: String(e.message || e) }
      }
      postgresTesting = false
    }
  }

  async function saveSettings(ev) {
    ev.preventDefault()
    if (!allowDebug) return
    saving = true
    error = ''
    notice = ''
    warning = ''
    try {
      const res = await apiPost('config', {
        target,
        namespace,
        postgres: postgresDsn,
        clear_postgres: clearPostgres,
        embedder: {
          enabled: embEnabled,
          provider: embProvider,
          base_url: embBaseUrl,
          model: embModel,
          dim: Number(embDim) || 1024,
          max_chars: Number(embMaxChars) || 12000,
          api_key: embApiKey,
          clear_api_key: embClearKey,
        },
        judge: {
          enabled: jdgEnabled,
          provider: jdgProvider,
          base_url: jdgBaseUrl,
          model: jdgModel,
          api_key: jdgApiKey,
          clear_api_key: jdgClearKey,
          timeout_secs: Number(jdgTimeout) || 180,
          default_margin: Number(jdgMargin),
          min_tentative_p: Number(jdgMinTentative),
          corroboration_alpha: Number(jdgAlpha),
          include_tentative: jdgIncludeTentative,
        },
        llm: {
          enabled: llmEnabled,
          provider: llmProvider,
          base_url: llmBaseUrl,
          model: llmModel,
          api_key: llmApiKey,
          clear_api_key: llmClearKey,
          max_tokens: Number(llmMaxTokens) || 8192,
          timeout_secs: Number(llmTimeout) || 300,
          enable_thinking: llmThinking,
        },
        profile,
        fallback_profile: fallbackProfile,
        fallback_cooldown_secs: Number(cooldownSecs) || 300,
        reload: true,
      })
      rawPayload = res.config ?? rawPayload
      if (res.config?.effective) hydrateFrom(res.config.effective)
      notice = `Saved to ${res.path}${res.reloaded ? ' and hot-reloaded active Epistia instance.' : '.'}`
      if (res.warning) warning = res.warning
      if (onReloaded) await onReloaded()
    } catch (e) {
      error = String(e.message || e)
    }
    saving = false
  }

  $effect(() => {
    const _db = activeDb
    loadConfig()
  })
</script>

<form class="settings-wrap" onsubmit={saveSettings}>
  <div class="settings-head">
    <div class="settings-title">
      <h2>Server &amp; Provider Settings</h2>
      <span class="badge">Sidecar &amp; Global Config</span>
      {#if !allowDebug}
        <span class="badge">read-only</span>
      {/if}
    </div>
    <div class="settings-actions">
      <button type="button" class="ghost" onclick={loadConfig} disabled={loading}>
        {loading ? 'Loading…' : '↻ Reload'}
      </button>
      <button type="submit" class="primary" disabled={!allowDebug || saving}>
        {saving ? 'Saving & Reloading…' : 'Save & Hot-Reload'}
      </button>
    </div>
  </div>

  {#if !allowDebug}
    <div class="set-banner warn">
      Read-only mode: restart <span class="mono">epistia-view</span> with <span class="mono">--allow-debug</span> to test connections and save configuration changes.
    </div>
  {/if}
  {#if error}
    <div class="set-banner err">{error}</div>
  {/if}
  {#if warning}
    <div class="set-banner warn">{warning}</div>
  {/if}
  {#if notice}
    <div class="set-banner ok">{notice}</div>
  {/if}

  <!-- Target & Quick Presets -->
  <div class="ingest-card">
    <div class="panel-head">
      <span>Configuration Target &amp; Quick Presets</span>
      <span class="mono muted-xs">Tip: always use &#36;&#123;ENV_VAR&#125; for API keys</span>
    </div>
    <div class="ingest-body">
      <div class="two-col">
        <label class="field">
          <span>Write target</span>
          <select bind:value={target} disabled={!allowDebug}>
            <option value="sidecar" disabled={!rawPayload?.can_save_sidecar}>
              Database Sidecar ({rawPayload?.sidecar_path || 'unavailable for :memory:'})
            </option>
            <option value="default" disabled={!rawPayload?.can_save_default}>
              Workspace default.yaml ({rawPayload?.default_path || 'unavailable'})
            </option>
          </select>
        </label>
        <label class="field">
          <span>Default Namespace</span>
          <input bind:value={namespace} placeholder="default" disabled={!allowDebug} />
        </label>
      </div>

      <div class="preset-row">
        <span class="muted-xs">Quick presets:</span>
        <button type="button" class="ghost" disabled={!allowDebug} onclick={() => applyPreset('kev')}>
          Local Ollama + Kev (Zero-Key)
        </button>
        <button type="button" class="ghost" disabled={!allowDebug} onclick={() => applyPreset('gemini')}>
          Google Gemini All-in-One (Free AI Studio)
        </button>
        <button type="button" class="ghost" disabled={!allowDebug} onclick={() => applyPreset('jev')}>
          OpenRouter All-in-One (Jev + Claude)
        </button>
        <button type="button" class="ghost" disabled={!allowDebug} onclick={() => applyPreset('anthropic')}>
          Anthropic + Voyage AI + Jev
        </button>
      </div>
    </div>
  </div>

  <div class="settings-grid">
    <!-- Card 1: Embedder -->
    <div class="ingest-card">
      <div class="panel-head">
        <span>1 · Embedder Server (Hybrid Vector Recall)</span>
        <label class="tb-check">
          <input type="checkbox" bind:checked={embEnabled} disabled={!allowDebug} />
          Enabled
        </label>
      </div>
      <div class="ingest-body">
        <div class="two-col">
          <label class="field">
            <span>Provider</span>
            <select bind:value={embProvider} disabled={!allowDebug || !embEnabled}>
              <option value="ollama">Ollama (/api/embed)</option>
              <option value="openai">OpenAI-compatible (OpenAI, Gemini, OpenRouter, vLLM)</option>
              <option value="voyage">Voyage AI (Anthropic partner · output_dimension)</option>
            </select>
          </label>
          <label class="field">
            <span>Vector Dim</span>
            <input type="number" bind:value={embDim} min="64" max="8192" disabled={!allowDebug || !embEnabled} />
          </label>
        </div>

        <label class="field">
          <span>Base URL</span>
          <input bind:value={embBaseUrl} placeholder="http://127.0.0.1:11434" disabled={!allowDebug || !embEnabled} />
        </label>

        <label class="field">
          <span>Model</span>
          <input bind:value={embModel} list="emb-models-list" placeholder="qwen3-embedding:4b" disabled={!allowDebug || !embEnabled} />
          <datalist id="emb-models-list">
            {#each embModels as m}<option value={m}></option>{/each}
          </datalist>
        </label>

        <div class="two-col">
          <label class="field">
            <span>API Key ({embKeyConfigured && !embApiKey ? 'literal secret stored' : '${ENV_VAR} recommended'})</span>
            <input bind:value={embApiKey} placeholder={'${OPENAI_API_KEY}'} disabled={!allowDebug || !embEnabled} />
          </label>
          <label class="field">
            <span>Max Embed Chars</span>
            <input type="number" bind:value={embMaxChars} min="0" max="100000" disabled={!allowDebug || !embEnabled} />
          </label>
        </div>

        {#if embKeyConfigured}
          <label class="tb-check">
            <input type="checkbox" bind:checked={embClearKey} disabled={!allowDebug || !embEnabled} />
            Clear stored API key on save
          </label>
        {/if}

        <div class="test-row">
          <button type="button" disabled={!allowDebug || !embEnabled || embTesting} onclick={() => runTest('embedder')}>
            {embTesting ? 'Testing embedder…' : '⚡ Test & Discover Models'}
          </button>
          {#if embTest}
            <span class="badge {embTest.ok ? 'confirmed' : 'rejected'}">
              {embTest.ok ? `OK · ${embTest.latency_ms}ms` : 'Failed'}
            </span>
          {/if}
        </div>
        {#if embTest}
          <div class="test-msg" class:ok={embTest.ok} class:err={!embTest.ok}>{embTest.message}</div>
        {/if}
      </div>
    </div>

    <!-- Card 2: Judge -->
    <div class="ingest-card">
      <div class="panel-head">
        <span>2 · Epistemic Judge (Verification &amp; Reasoning)</span>
        <label class="tb-check">
          <input type="checkbox" bind:checked={jdgEnabled} disabled={!allowDebug} />
          Enabled
        </label>
      </div>
      <div class="ingest-body">
        <div class="two-col">
          <label class="field">
            <span>Protocol</span>
            <select bind:value={jdgProvider} disabled={!allowDebug || !jdgEnabled}>
              <option value="systemone">System One Protocol — Jev (OpenRouter) / Open Kev (Ollama)</option>
              <option value="gemini">Google Gemini Decisions API (gemini-decision-1 · Free AI Studio tier)</option>
            </select>
          </label>
          <label class="field">
            <span>Timeout (secs)</span>
            <input type="number" bind:value={jdgTimeout} min="10" max="600" disabled={!allowDebug || !jdgEnabled} />
          </label>
        </div>

        <label class="field">
          <span>Base URL</span>
          <input bind:value={jdgBaseUrl} placeholder="http://127.0.0.1:11434" disabled={!allowDebug || !jdgEnabled} />
        </label>

        <label class="field">
          <span>Model</span>
          <input bind:value={jdgModel} list="jdg-models-list" placeholder="kev:9b-nvfp4 (Ollama), gemini-decision-1 (Google), or typesafe/jev-1.14 (OpenRouter)" disabled={!allowDebug || !jdgEnabled} />
          <datalist id="jdg-models-list">
            {#each jdgModels as m}<option value={m}></option>{/each}
          </datalist>
        </label>

        <label class="field">
          <span>API Key ({jdgKeyConfigured && !jdgApiKey ? 'literal secret stored' : '${ENV_VAR} recommended'})</span>
          <input bind:value={jdgApiKey} placeholder={'${OPENROUTER_API_KEY}'} disabled={!allowDebug || !jdgEnabled} />
        </label>

        <div class="three-col">
          <label class="field">
            <span>Margin Gate</span>
            <input type="number" step="0.01" min="0" max="0.5" bind:value={jdgMargin} disabled={!allowDebug || !jdgEnabled} />
          </label>
          <label class="field">
            <span>Min Tentative p</span>
            <input type="number" step="0.01" min="0.3" max="0.95" bind:value={jdgMinTentative} disabled={!allowDebug || !jdgEnabled} />
          </label>
          <label class="field">
            <span>Corroboration α</span>
            <input type="number" step="0.01" min="0" max="1" bind:value={jdgAlpha} disabled={!allowDebug || !jdgEnabled} />
          </label>
        </div>

        <label class="tb-check">
          <input type="checkbox" bind:checked={jdgIncludeTentative} disabled={!allowDebug || !jdgEnabled} />
          Include tentative edges in graph traversal &amp; reasoning
        </label>

        {#if jdgKeyConfigured}
          <label class="tb-check">
            <input type="checkbox" bind:checked={jdgClearKey} disabled={!allowDebug || !jdgEnabled} />
            Clear stored API key on save
          </label>
        {/if}

        <div class="test-row">
          <button type="button" disabled={!allowDebug || !jdgEnabled || jdgTesting} onclick={() => runTest('judge')}>
            {jdgTesting ? 'Probing judge…' : '⚡ Test Judge Probe'}
          </button>
          {#if jdgTest}
            <span class="badge {jdgTest.ok ? 'confirmed' : 'rejected'}">
              {jdgTest.ok ? `OK · ${jdgTest.latency_ms}ms` : 'Failed'}
            </span>
          {/if}
        </div>
        {#if jdgTest}
          <div class="test-msg" class:ok={jdgTest.ok} class:err={!jdgTest.ok}>{jdgTest.message}</div>
        {/if}
      </div>
    </div>

    <!-- Card 3: LLM -->
    <div class="ingest-card">
      <div class="panel-head">
        <span>3 · LLM Server (Ingest, Ask Router &amp; Summaries)</span>
        <label class="tb-check">
          <input type="checkbox" bind:checked={llmEnabled} disabled={!allowDebug} />
          Enabled
        </label>
      </div>
      <div class="ingest-body">
        <label class="field">
          <span>Protocol</span>
          <select bind:value={llmProvider} disabled={!allowDebug || !llmEnabled}>
            <option value="openai">OpenAI-compatible (OpenAI, Gemini, OpenRouter, Ollama, DeepSeek, Groq)</option>
            <option value="anthropic">Anthropic Native (/v1/messages · Claude direct)</option>
          </select>
        </label>

        <label class="field">
          <span>Base URL</span>
          <input bind:value={llmBaseUrl} placeholder="http://127.0.0.1:11434, https://generativelanguage.googleapis.com/v1beta/openai, or https://api.anthropic.com" disabled={!allowDebug || !llmEnabled} />
        </label>

        <label class="field">
          <span>Model</span>
          <input bind:value={llmModel} list="llm-models-list" placeholder="qwen3:8b" disabled={!allowDebug || !llmEnabled} />
          <datalist id="llm-models-list">
            {#each llmModels as m}<option value={m}></option>{/each}
          </datalist>
        </label>

        <label class="field">
          <span>API Key ({llmKeyConfigured && !llmApiKey ? 'literal secret stored' : '${ENV_VAR} recommended'})</span>
          <input bind:value={llmApiKey} placeholder={'${OPENROUTER_API_KEY}'} disabled={!allowDebug || !llmEnabled} />
        </label>

        <div class="two-col">
          <label class="field">
            <span>Max Tokens</span>
            <input type="number" bind:value={llmMaxTokens} min="256" max="65536" disabled={!allowDebug || !llmEnabled} />
          </label>
          <label class="field">
            <span>Timeout (secs)</span>
            <input type="number" bind:value={llmTimeout} min="10" max="900" disabled={!allowDebug || !llmEnabled} />
          </label>
        </div>

        <label class="tb-check">
          <input type="checkbox" bind:checked={llmThinking} disabled={!allowDebug || !llmEnabled} />
          Enable model thinking tokens
        </label>

        {#if llmKeyConfigured}
          <label class="tb-check">
            <input type="checkbox" bind:checked={llmClearKey} disabled={!allowDebug || !llmEnabled} />
            Clear stored API key on save
          </label>
        {/if}

        <div class="test-row">
          <button type="button" disabled={!allowDebug || !llmEnabled || llmTesting} onclick={() => runTest('llm')}>
            {llmTesting ? 'Discovering models…' : '⚡ Test & Discover Models'}
          </button>
          {#if llmTest}
            <span class="badge {llmTest.ok ? 'confirmed' : 'rejected'}">
              {llmTest.ok ? `OK · ${llmTest.latency_ms}ms` : 'Failed'}
            </span>
          {/if}
        </div>
        {#if llmTest}
          <div class="test-msg" class:ok={llmTest.ok} class:err={!llmTest.ok}>{llmTest.message}</div>
        {/if}
      </div>
    </div>

    <!-- Card 4: Storage Backend, Hybrid Profiles & Docling -->
    <div class="ingest-card">
      <div class="panel-head">
        <span>4 · Storage Backend, Profiles &amp; Converter</span>
        <span class="badge {rawPayload?.postgres_compiled ? 'confirmed' : ''}">
          {rawPayload?.postgres_compiled ? 'SQLite + PostgreSQL' : 'SQLite'}
        </span>
      </div>
      <div class="ingest-body">
        <div class="section-title"><span>PostgreSQL + pgvector Backend (Optional)</span></div>
        <label class="field">
          <span>
            PostgreSQL DSN ({postgresConfigured && !postgresDsn ? 'literal credentials stored' : '${EPISTIA_POSTGRES} recommended'})
          </span>
          <input
            bind:value={postgresDsn}
            placeholder={'${EPISTIA_POSTGRES} or postgres://user:pass@127.0.0.1:5432/epistia'}
            disabled={!allowDebug}
          />
        </label>
        {#if postgresConfigured}
          <label class="tb-check">
            <input type="checkbox" bind:checked={clearPostgres} disabled={!allowDebug} />
            Clear PostgreSQL DSN (use local SQLite)
          </label>
        {/if}
        <div class="test-row">
          <button type="button" disabled={!allowDebug || !postgresDsn || postgresTesting} onclick={() => runTest('postgres')}>
            {postgresTesting ? 'Testing PostgreSQL…' : '⚡ Test PostgreSQL + pgvector'}
          </button>
          {#if postgresTest}
            <span class="badge {postgresTest.ok ? 'confirmed' : 'rejected'}">
              {postgresTest.ok ? `OK · ${postgresTest.latency_ms}ms` : 'Failed'}
            </span>
          {/if}
        </div>
        {#if postgresTest}
          <div class="test-msg" class:ok={postgresTest.ok} class:err={!postgresTest.ok}>{postgresTest.message}</div>
        {/if}

        <div class="section-title"><span>Hybrid Profiles</span></div>
        <div class="two-col">
          <label class="field">
            <span>Active Profile</span>
            <input bind:value={profile} list="profiles-list" placeholder="(none — use top-level config)" disabled={!allowDebug} />
            <datalist id="profiles-list">
              {#each availableProfiles as p}<option value={p}></option>{/each}
            </datalist>
          </label>
          <label class="field">
            <span>Fallback Profile</span>
            <input bind:value={fallbackProfile} list="profiles-list" placeholder="none" disabled={!allowDebug} />
          </label>
        </div>

        <label class="field">
          <span>Fallback Cooldown (seconds)</span>
          <input type="number" bind:value={cooldownSecs} min="10" max="3600" disabled={!allowDebug} />
        </label>

        <div class="section-title"><span>Docling Serve (PDF/DOCX → Markdown)</span></div>
        <label class="field">
          <span>Docling URL (configured via <span class="mono">EPISTIA_DOCLING_URL</span>)</span>
          <input bind:value={doclingUrl} placeholder="http://127.0.0.1:5001" disabled={!allowDebug} />
        </label>
        <div class="test-row">
          <button type="button" disabled={!allowDebug || doclingTesting} onclick={() => runTest('docling')}>
            {doclingTesting ? 'Checking /health…' : '⚡ Check Docling Health'}
          </button>
          {#if doclingTest}
            <span class="badge {doclingTest.ok ? 'confirmed' : 'rejected'}">
              {doclingTest.ok ? `OK · ${doclingTest.latency_ms}ms` : 'Offline'}
            </span>
          {/if}
        </div>
        {#if doclingTest}
          <div class="test-msg" class:ok={doclingTest.ok} class:err={!doclingTest.ok}>{doclingTest.message}</div>
        {/if}
      </div>
    </div>
  </div>
</form>

<style>
  .settings-wrap {
    width: 100%;
    max-width: 1240px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 14px;
    padding-bottom: 24px;
  }

  .settings-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }

  .settings-title {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  .settings-title h2 {
    margin: 0;
    font-size: 16px;
    font-weight: 700;
    color: var(--text-strong);
  }

  .settings-actions {
    display: flex;
    gap: 8px;
    align-items: center;
  }

  .set-banner {
    padding: 9px 12px;
    border-radius: 8px;
    font-size: 12.5px;
  }

  .set-banner.err {
    background: rgba(251, 113, 133, 0.14);
    border: 1px solid rgba(251, 113, 133, 0.35);
    color: #fecdd3;
  }

  .set-banner.warn {
    background: rgba(251, 191, 36, 0.12);
    border: 1px solid rgba(251, 191, 36, 0.32);
    color: #fde68a;
  }

  .set-banner.ok {
    background: rgba(74, 222, 128, 0.12);
    border: 1px solid rgba(74, 222, 128, 0.32);
    color: #bbf7d0;
  }

  .preset-row {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  .settings-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 14px;
  }

  .three-col {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
  }

  .test-row {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 4px;
  }

  .test-msg {
    font-size: 12px;
    padding: 6px 8px;
    border-radius: 6px;
  }

  .test-msg.ok {
    background: rgba(74, 222, 128, 0.09);
    color: #86efac;
  }

  .test-msg.err {
    background: rgba(251, 113, 133, 0.1);
    color: #fda4af;
  }

  .muted-xs {
    font-size: 11px;
    color: var(--muted);
  }

  @media (max-width: 960px) {
    .settings-grid,
    .three-col {
      grid-template-columns: 1fr;
    }
  }
</style>
