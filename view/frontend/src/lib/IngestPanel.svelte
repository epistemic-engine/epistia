<script>
  import { onMount, onDestroy } from 'svelte'
  import { api, apiPost, apiUpload } from './api.js'

  let {
    namespaces = [],
    activeNs = '',
    activeDb = '',
    allowDebug = false,
    onComplete = () => {},
    onOpenGraph = () => {},
  } = $props()

  let sourceTab = $state('file') // 'file' | 'url' | 'text'
  let targetNs = $state('')
  let targetLayer = $state('base')
  let customTitle = $state('')
  let urlInput = $state('')
  let textTitle = $state('')
  let textUri = $state('')
  let textBody = $state('')
  let selectedFiles = $state([])
  let dragOver = $state(false)
  let fileInputEl = $state(null)

  // Pipeline options
  let semanticChunking = $state(true)
  let entail = $state(true)
  let linkVariants = $state(true)
  let checkContradictions = $state(false)
  let forceReingest = $state(false)
  let updateExisting = $state(false)
  let referenceDate = $state('')
  let maxUnitChars = $state(8000)
  let concurrency = $state(2)

  // Status & jobs
  let statusInfo = $state(null)
  let jobs = $state([])
  let submitting = $state(false)
  let localError = $state('')
  let expandedLogs = $state({})
  let completedSeen = new Set()
  let pollTimer = null

  let lastActiveDb = ''
  $effect(() => {
    if (activeDb && activeDb !== lastActiveDb) {
      lastActiveDb = activeDb
      refreshStatus()
    }
  })

  let lastActiveNs = ''
  $effect(() => {
    if (activeNs && activeNs !== lastActiveNs) {
      lastActiveNs = activeNs
      targetNs = activeNs
    }
  })

  function fmtBytes(n) {
    if (n < 1024) return `${n} B`
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`
    return `${(n / (1024 * 1024)).toFixed(2)} MB`
  }

  function fmtDuration(ms) {
    if (!ms) return ''
    if (ms < 1000) return `${ms} ms`
    return `${(ms / 1000).toFixed(1)}s`
  }

  function stageIndex(st) {
    switch (st) {
      case 'queued': return 0
      case 'fetching':
      case 'converting': return 1
      case 'ingesting': return 2
      case 'entailing': return 3
      case 'linking': return 4
      case 'done': return 5
      default: return -1
    }
  }

  function isActiveStatus(st) {
    return st !== 'done' && st !== 'failed'
  }

  async function refreshStatus() {
    try {
      statusInfo = await api('ingest/status')
    } catch (e) {
      localError = String(e.message || e)
    }
  }

  async function refreshJobs() {
    try {
      const res = await api('ingest/jobs')
      const list = res.jobs ?? []
      jobs = list
      let anyActive = false
      for (const j of list) {
        if (isActiveStatus(j.status)) {
          anyActive = true
        } else if (j.status === 'done' && !completedSeen.has(j.id)) {
          completedSeen.add(j.id)
          onComplete(j.namespace)
        }
      }
      if (anyActive) {
        schedulePoll()
      } else {
        stopPoll()
      }
    } catch (e) {
      localError = String(e.message || e)
      stopPoll()
    }
  }

  function schedulePoll() {
    if (pollTimer) return
    pollTimer = setInterval(refreshJobs, 700)
  }

  function stopPoll() {
    if (pollTimer) {
      clearInterval(pollTimer)
      pollTimer = null
    }
  }

  function addFiles(fileList) {
    const incoming = Array.from(fileList || [])
    if (!incoming.length) return
    const existingKeys = new Set(selectedFiles.map((f) => `${f.name}:${f.size}`))
    const merged = [...selectedFiles]
    for (const f of incoming) {
      const k = `${f.name}:${f.size}`
      if (!existingKeys.has(k)) {
        merged.push(f)
        existingKeys.add(k)
      }
    }
    selectedFiles = merged
  }

  function removeFile(idx) {
    selectedFiles = selectedFiles.filter((_, i) => i !== idx)
  }

  function onDrop(ev) {
    ev.preventDefault()
    dragOver = false
    addFiles(ev.dataTransfer?.files)
  }

  async function submitIngest(ev) {
    ev.preventDefault()
    localError = ''
    const ns = (targetNs || activeNs || 'default').trim()

    submitting = true
    try {
      let res
      if (sourceTab === 'file') {
        if (!selectedFiles.length) {
          throw new Error('Select or drop at least one file (.md, .pdf, .docx, .html, .txt).')
        }
        const fd = new FormData()
        for (const f of selectedFiles) {
          fd.append('file', f, f.name)
        }
        fd.append('ns', ns)
        if (targetLayer.trim()) fd.append('layer', targetLayer.trim())
        if (customTitle.trim()) fd.append('title', customTitle.trim())
        if (referenceDate.trim()) fd.append('reference_date', referenceDate.trim())
        fd.append('max_unit_chars', String(maxUnitChars))
        fd.append('semantic_chunking', String(semanticChunking))
        fd.append('concurrency', String(concurrency))
        fd.append('entail_concurrency', String(concurrency))
        fd.append('entail', String(entail))
        fd.append('check_contradictions', String(checkContradictions))
        fd.append('link_variants', String(linkVariants))
        fd.append('force', String(forceReingest))
        fd.append('update_existing', String(updateExisting))
        res = await apiUpload('ingest/upload', fd)
        selectedFiles = []
        customTitle = ''
      } else if (sourceTab === 'url') {
        if (!urlInput.trim()) {
          throw new Error('Enter an http:// or https:// URL.')
        }
        res = await apiPost('ingest/url', {
          url: urlInput.trim(),
          ns,
          layer: targetLayer.trim() || undefined,
          title: customTitle.trim() || undefined,
          reference_date: referenceDate.trim() || undefined,
          max_unit_chars: Number(maxUnitChars),
          semantic_chunking: semanticChunking,
          concurrency: Number(concurrency),
          entail_concurrency: Number(concurrency),
          entail,
          check_contradictions: checkContradictions,
          link_variants: linkVariants,
          force: forceReingest,
          update_existing: updateExisting,
        })
        urlInput = ''
        customTitle = ''
      } else {
        if (!textBody.trim()) {
          throw new Error('Paste some Markdown content first.')
        }
        res = await apiPost('ingest/text', {
          title: textTitle.trim() || 'Untitled Note',
          uri: textUri.trim() || undefined,
          markdown: textBody,
          ns,
          layer: targetLayer.trim() || undefined,
          reference_date: referenceDate.trim() || undefined,
          max_unit_chars: Number(maxUnitChars),
          semantic_chunking: semanticChunking,
          concurrency: Number(concurrency),
          entail_concurrency: Number(concurrency),
          entail,
          check_contradictions: checkContradictions,
          link_variants: linkVariants,
          force: forceReingest,
          update_existing: updateExisting,
        })
        textTitle = ''
        textUri = ''
        textBody = ''
      }
      if (res?.job_id) {
        expandedLogs = { ...expandedLogs, [res.job_id]: true }
      }
      await refreshJobs()
      schedulePoll()
    } catch (e) {
      localError = String(e.message || e)
    }
    submitting = false
  }

  onMount(async () => {
    await Promise.all([refreshStatus(), refreshJobs()])
    // Mark already-finished jobs so we don't trigger redundant refreshes on tab open
    for (const j of jobs) {
      if (j.status === 'done') completedSeen.add(j.id)
    }
  })

  onDestroy(stopPoll)
</script>

<div class="ingest-page">
  <!-- Readiness header -->
  <div class="ingest-status-bar">
    <div class="ingest-status-left">
      <strong style="color:var(--text-strong);font-size:14px">Ingest Studio</strong>
      <span class="muted-sep">·</span>
      {#if statusInfo}
        <span class="badge profile" title={`Extractor endpoint: ${statusInfo.llm?.base_url}`}>
          LLM: {statusInfo.llm?.model}{#if statusInfo.llm?.fallback_model} → {statusInfo.llm.fallback_model}{/if}
        </span>
        {#if statusInfo.docling?.online}
          <span class="badge ok" title={`Docling Serve reachable at ${statusInfo.docling.url}`}>
            ● Docling online
          </span>
        {:else}
          <span class="badge warn" title={`Docling Serve not reachable at ${statusInfo.docling?.url ?? 'http://127.0.0.1:5001'} — Markdown & HTML fallback work natively`}>
            ○ Docling offline (MD + HTML ready)
          </span>
        {/if}
        {#if statusInfo.judge}
          <span class="badge ok">Judge: {statusInfo.judge}</span>
        {:else}
          <span class="badge">no judge</span>
        {/if}
      {:else}
        <span class="badge">checking pipeline…</span>
      {/if}
    </div>
    <button class="ghost" onclick={refreshStatus} title="Re-check Docling & provider status">↻ Check backends</button>
  </div>

  {#if !allowDebug}
    <div class="error-bar" style="margin:0 0 14px">
      <span>Read-only mode active. Restart <span class="mono">epistia-view</span> with <span class="mono">--allow-debug</span> to ingest documents from Epistia Studio.</span>
    </div>
  {/if}

  {#if localError}
    <div class="error-bar" style="margin:0 0 14px">
      <span>{localError}</span>
      <button onclick={() => (localError = '')}>✕</button>
    </div>
  {/if}

  <div class="ingest-grid">
    <!-- LEFT: Source & Options -->
    <form class="ingest-card" onsubmit={submitIngest}>
      <div class="panel-head">
        <span>Document source</span>
        <div class="seg">
          <button type="button" class:active={sourceTab === 'file'} onclick={() => (sourceTab = 'file')}>Upload files</button>
          <button type="button" class:active={sourceTab === 'url'} onclick={() => (sourceTab = 'url')}>From URL</button>
          <button type="button" class:active={sourceTab === 'text'} onclick={() => (sourceTab = 'text')}>Paste MD</button>
        </div>
      </div>

      <div class="ingest-body">
        {#if sourceTab === 'file'}
          <div
            class="dropzone"
            class:over={dragOver}
            ondragover={(e) => { e.preventDefault(); dragOver = true }}
            ondragleave={() => (dragOver = false)}
            ondrop={onDrop}
            onclick={() => fileInputEl?.click()}
            role="button"
            tabindex="0"
            onkeydown={(e) => e.key === 'Enter' && fileInputEl?.click()}
          >
            <div class="drop-icon">✦</div>
            <div class="drop-title">Drop files here or click to browse</div>
            <div class="drop-sub">
              Native: <span class="mono">.md .txt</span> · Via Docling: <span class="mono">.pdf .docx .pptx .xlsx .html .png .jpg</span>
            </div>
            <input
              bind:this={fileInputEl}
              type="file"
              multiple
              accept=".md,.markdown,.txt,.pdf,.docx,.pptx,.xlsx,.html,.htm,.png,.jpg,.jpeg"
              style="display:none"
              onchange={(e) => { addFiles(e.currentTarget.files); e.currentTarget.value = '' }}
            />
          </div>

          {#if selectedFiles.length > 0}
            <div class="file-list">
              {#each selectedFiles as f, idx (`${f.name}:${f.size}`)}
                <div class="file-pill">
                  <span class="file-name">{f.name}</span>
                  <span class="mono" style="color:var(--muted)">{fmtBytes(f.size)}</span>
                  <button type="button" class="ghost" style="padding:1px 5px" onclick={() => removeFile(idx)}>✕</button>
                </div>
              {/each}
            </div>
          {/if}

          {#if selectedFiles.length <= 1}
            <label class="field">
              <span>Title override <em class="muted-opt">(optional)</em></span>
              <input bind:value={customTitle} placeholder="Defaults to filename stem" />
            </label>
          {/if}

        {:else if sourceTab === 'url'}
          <label class="field">
            <span>Document or webpage URL</span>
            <input
              type="url"
              bind:value={urlInput}
              placeholder="https://arxiv.org/pdf/2404.16130 or https://example.com/article"
              required
            />
          </label>
          <p class="note" style="margin-top:4px">
            Supports raw Markdown/text, web pages (via Docling or built-in HTML fallback), and PDF/DOCX links (via Docling Serve).
          </p>
          <label class="field">
            <span>Title override <em class="muted-opt">(optional)</em></span>
            <input bind:value={customTitle} placeholder="Auto-detected from HTML <title> or URL" />
          </label>

        {:else}
          <div class="two-col">
            <label class="field">
              <span>Document title</span>
              <input bind:value={textTitle} placeholder="e.g. Architecture Notes" />
            </label>
            <label class="field">
              <span>Source URI <em class="muted-opt">(optional)</em></span>
              <input bind:value={textUri} placeholder="studio://note/..." />
            </label>
          </div>
          <label class="field">
            <span>Markdown content</span>
            <textarea
              bind:value={textBody}
              rows="9"
              placeholder="# Heading&#10;&#10;Paste Markdown or plain text to extract into the knowledge graph…"
            ></textarea>
          </label>
        {/if}

        <div class="section-title" style="margin-top:16px"><span>Target &amp; Pipeline</span></div>

        <div class="two-col">
          <label class="field">
            <span>Target namespace</span>
            <input
              list="ingest-ns-list"
              bind:value={targetNs}
              placeholder="Pick existing or type new…"
            />
            <datalist id="ingest-ns-list">
              {#each namespaces as n}<option value={n}></option>{/each}
            </datalist>
          </label>
          <label class="field">
            <span>Target layer</span>
            <input
              bind:value={targetLayer}
              placeholder="base"
              title="Overlay layer for newly extracted nodes & edges (default: base)"
            />
          </label>
        </div>

        <div class="two-col">
          <label class="field">
            <span>Reference date <em class="muted-opt">(bi-temporal)</em></span>
            <input type="date" bind:value={referenceDate} />
          </label>
          <label class="field">
            <span>Max unit chars / waves</span>
            <div style="display:flex;gap:6px">
              <input type="number" bind:value={maxUnitChars} min="1000" max="32000" step="500" style="flex:2" />
              <input type="number" bind:value={concurrency} min="1" max="6" style="flex:1" title="Parallel waves" />
            </div>
          </label>
        </div>

        <div class="check-grid">
          <label class="tb-check" title="Split long sections & heading-less docs at embedding cosine topic shifts + inject read-only context bridge">
            <input type="checkbox" bind:checked={semanticChunking} />
            Semantic chunking
          </label>
          <label class="tb-check">
            <input type="checkbox" bind:checked={entail} />
            Entail with Judge (P1)
          </label>
          <label class="tb-check">
            <input type="checkbox" bind:checked={linkVariants} />
            Link variants (variant_of)
          </label>
          <label class="tb-check">
            <input type="checkbox" bind:checked={checkContradictions} />
            Check contradictions (P4)
          </label>
          <label class="tb-check" title="Diff against previous document version by URI: skip unchanged sections, bi-temporally supersede removed/changed edges, extract only deltas">
            <input type="checkbox" bind:checked={updateExisting} />
            Incremental update (v1 → v2)
          </label>
          <label class="tb-check">
            <input type="checkbox" bind:checked={forceReingest} />
            Force re-ingest
          </label>
        </div>

        <button
          class="primary ingest-submit"
          type="submit"
          disabled={submitting || !allowDebug}
        >
          {submitting ? 'Starting pipeline…' : '✦ Ingest into Graph'}
        </button>
      </div>
    </form>

    <!-- RIGHT: Live Jobs & Progress -->
    <div class="ingest-card">
      <div class="panel-head">
        <span>Pipeline activity ({jobs.length})</span>
        <button class="ghost" onclick={refreshJobs}>↻ Refresh</button>
      </div>
      <div class="ingest-body jobs-scroll">
        {#if jobs.length === 0}
          <div class="empty" style="padding:24px 6px;line-height:1.6">
            <strong style="color:var(--text-strong);font-style:normal;display:block;margin-bottom:6px">No ingest jobs yet</strong>
            Drop a PDF, DOCX, HTML, or Markdown file on the left — or paste a URL — to convert, extract entities &amp; relations, verify edges with P1 entailment, and refresh the graph live.
          </div>
        {:else}
          {#each jobs as j (j.id)}
            {@const active = isActiveStatus(j.status)}
            {@const step = stageIndex(j.status)}
            {@const pct = j.units_total > 0 ? Math.min(100, Math.round((j.units_done / j.units_total) * 100)) : (j.status === 'done' ? 100 : 12)}
            <div class="job-card" class:active class:failed={j.status === 'failed'}>
              <div class="job-head">
                <span class="badge kind">{j.kind}</span>
                <strong class="job-title" title={j.uri}>{j.title}</strong>
                <span class="badge mono">{j.namespace}</span>
                <span class="badge {j.status === 'done' ? 'confirmed' : j.status === 'failed' ? 'rejected' : 'profile'}">
                  {#if active}● {/if}{j.status}
                </span>
                {#if j.duration_ms > 0}
                  <span class="mono" style="color:var(--muted)">{fmtDuration(j.duration_ms)}</span>
                {/if}
              </div>

              <!-- Stage stepper -->
              <div class="stepper">
                {#each ['Convert', 'Extract', 'Entail', 'Variants', 'Done'] as label, i}
                  <div class="step-item" class:done={step > i + 1 || j.status === 'done'} class:cur={active && step === i + 1}>
                    <span class="step-dot"></span>
                    <span>{label}</span>
                  </div>
                {/each}
              </div>

              {#if active || j.units_total > 0}
                <div class="prog-row">
                  <div class="prog-track">
                    <div class="prog-fill" class:pulse={active} style="width:{pct}%"></div>
                  </div>
                  <span class="mono" style="color:var(--muted);min-width:74px;text-align:right">
                    {#if j.units_total > 0}
                      {j.units_done}/{j.units_total} units
                    {:else}
                      {j.status}…
                    {/if}
                  </span>
                </div>
                {#if active && j.current_heading}
                  <div class="mono" style="color:var(--accent);font-size:10.5px;margin-top:4px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">
                    ▸ {j.current_heading}
                  </div>
                {/if}
              {/if}

              <div class="job-metrics">
                <span class="badge">+{j.nodes_created} nodes</span>
                {#if j.nodes_reused > 0}<span class="badge">{j.nodes_reused} reused</span>{/if}
                <span class="badge">+{j.edges_proposed} edges</span>
                {#if j.edges_confirmed > 0}<span class="badge confirmed">{j.edges_confirmed} confirmed</span>{/if}
                {#if j.edges_flagged > 0}<span class="badge proposed">{j.edges_flagged} review</span>{/if}
                {#if j.edges_rejected > 0}<span class="badge rejected">{j.edges_rejected} rejected</span>{/if}
                {#if j.variants_linked > 0}<span class="badge temporal">+{j.variants_linked} variants</span>{/if}
                {#if j.skipped_unchanged > 0}<span class="badge warn">{j.skipped_unchanged} unchanged</span>{/if}
              </div>

              {#if j.error}
                <div class="job-err">{j.error}</div>
              {/if}

              <div class="job-foot">
                <button
                  type="button"
                  class="ghost"
                  style="font-size:11px;padding:2px 7px"
                  onclick={() => (expandedLogs = { ...expandedLogs, [j.id]: !expandedLogs[j.id] })}
                >
                  {expandedLogs[j.id] ? '▾ Hide log' : `▸ Show log (${j.logs?.length ?? 0})`}
                </button>
                <div style="flex:1"></div>
                {#if j.status === 'done'}
                  <button type="button" class="primary" style="font-size:11.5px;padding:4px 10px" onclick={() => onOpenGraph(j.namespace)}>
                    View in Graph →
                  </button>
                {/if}
              </div>

              {#if expandedLogs[j.id] && (j.logs?.length ?? 0) > 0}
                <pre class="job-log">{j.logs.join('\n')}</pre>
              {/if}
            </div>
          {/each}
        {/if}
      </div>
    </div>
  </div>
</div>
