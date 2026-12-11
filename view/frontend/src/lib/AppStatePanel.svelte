<script>
  import { api, apiPost } from './api.js'

  let { ns = 'default', allowDebug = false, onMutated = null, onJumpNode = null } = $props()

  let subtab = $state('documents') // 'documents' | 'threads' | 'audit' | 'trash'
  let loading = $state(false)
  let error = $state('')
  let notice = $state('')

  // Overview
  let overview = $state(null)

  // Documents
  let selectedKind = $state('')
  let documents = $state([])
  let docFilter = $state('')
  let selectedDoc = $state(null)
  let docsLoading = $state(false)

  // Threads
  let selectedThreadKey = $state('')
  let messages = $state([])
  let msgsLoading = $state(false)

  // Audit
  let auditSummary = $state(null)
  let auditEvents = $state([])
  let auditScope = $state('')
  let auditOrigin = $state('')
  let auditLoading = $state(false)
  let auditBusy = $state(false)
  let showMarkdown = $state(false)
  let auditMarkdown = $state('')
  let mdLoading = $state(false)
  let mdCopied = $state(false)

  // Trash (soft-deleted nodes)
  let deletedTotal = $state(0)
  let deletedNodes = $state([])
  let deletedLoading = $state(false)
  let restoringId = $state('')
  let lastRestoredId = $state('')

  function fmtTs(ts) {
    if (!ts) return '—'
    return String(ts).slice(0, 19).replace('T', ' ')
  }

  function prettyJson(v) {
    try {
      return JSON.stringify(v ?? {}, null, 2)
    } catch {
      return String(v)
    }
  }

  function hasNonEmptyObj(v) {
    return v && typeof v === 'object' && !Array.isArray(v) && Object.keys(v).length > 0
  }

  const filteredDocuments = $derived.by(() => {
    const q = docFilter.trim().toLowerCase()
    if (!q) return documents
    return documents.filter((d) =>
      `${d.doc_key} ${d.title} ${d.body_text}`.toLowerCase().includes(q)
    )
  })

  async function loadOverview() {
    loading = true
    error = ''
    try {
      const res = await api('app/overview', { ns })
      overview = res
      auditSummary = res.audit_summary ?? null

      // Auto-select first document kind if current is absent
      const kinds = res.document_kinds ?? []
      if (kinds.length > 0) {
        if (!kinds.some((k) => k.kind === selectedKind)) {
          selectedKind = kinds[0].kind
        }
      } else {
        selectedKind = ''
        documents = []
        selectedDoc = null
      }

      // Auto-select first thread if current is absent
      const threads = res.threads ?? []
      if (threads.length > 0) {
        if (!threads.some((t) => t.thread_key === selectedThreadKey)) {
          selectedThreadKey = threads[0].thread_key
        }
      } else {
        selectedThreadKey = ''
        messages = []
      }
    } catch (e) {
      error = String(e.message || e)
    }
    loading = false
  }

  async function loadDocuments(kind) {
    if (!kind) {
      documents = []
      selectedDoc = null
      return
    }
    docsLoading = true
    error = ''
    try {
      const res = await api('app/documents', { ns, kind, limit: 200 })
      documents = res.documents ?? []
      if (selectedDoc && documents.some((d) => d.doc_key === selectedDoc.doc_key && d.kind === selectedDoc.kind)) {
        selectedDoc = documents.find((d) => d.doc_key === selectedDoc.doc_key && d.kind === selectedDoc.kind)
      } else {
        selectedDoc = documents[0] ?? null
      }
    } catch (e) {
      error = String(e.message || e)
    }
    docsLoading = false
  }

  async function loadMessages(threadKey) {
    if (!threadKey) {
      messages = []
      return
    }
    msgsLoading = true
    error = ''
    try {
      const res = await api('app/messages', { ns, thread_key: threadKey, limit: 500 })
      messages = res.messages ?? []
    } catch (e) {
      error = String(e.message || e)
    }
    msgsLoading = false
  }

  async function loadAudit() {
    auditLoading = true
    error = ''
    try {
      const res = await api('app/audit', {
        ns,
        scope: auditScope.trim() || undefined,
        origin: auditOrigin || undefined,
        limit: 150,
      })
      auditSummary = res.summary ?? auditSummary
      auditEvents = res.events ?? []
    } catch (e) {
      error = String(e.message || e)
    }
    auditLoading = false
  }

  async function loadAuditMarkdown() {
    mdLoading = true
    error = ''
    mdCopied = false
    try {
      const res = await api('app/audit/markdown', {
        ns,
        scope: auditScope.trim() || undefined,
      })
      auditMarkdown = res.markdown ?? ''
      showMarkdown = true
    } catch (e) {
      error = String(e.message || e)
    }
    mdLoading = false
  }

  async function copyMarkdown() {
    try {
      await navigator.clipboard.writeText(auditMarkdown)
      mdCopied = true
      setTimeout(() => (mdCopied = false), 2000)
    } catch (e) {
      error = 'Clipboard copy failed: ' + String(e.message || e)
    }
  }

  async function loadDeleted() {
    deletedLoading = true
    error = ''
    try {
      const res = await api('app/deleted', { ns, limit: 200 })
      deletedTotal = res.total ?? (res.nodes ?? []).length
      deletedNodes = res.nodes ?? []
    } catch (e) {
      error = String(e.message || e)
    }
    deletedLoading = false
  }

  async function refreshAll() {
    notice = ''
    await loadOverview()
    await Promise.all([
      selectedKind ? loadDocuments(selectedKind) : Promise.resolve(),
      selectedThreadKey ? loadMessages(selectedThreadKey) : Promise.resolve(),
      loadAudit(),
      loadDeleted(),
    ])
  }

  async function selectKind(kind) {
    selectedKind = kind
    await loadDocuments(kind)
  }

  async function selectThread(threadKey) {
    selectedThreadKey = threadKey
    await loadMessages(threadKey)
  }

  async function doUndoRedo(action) {
    if (!allowDebug) return
    auditBusy = true
    error = ''
    notice = ''
    try {
      const res = await apiPost(`app/${action}`, { ns, actor: 'studio' })
      if (res.performed && res.outcome) {
        const notes = res.outcome.batch_report?.notes ?? []
        const extra = notes.length > 0 ? ` (${notes.join('; ')})` : ''
        notice = `${action === 'undo' ? 'Undone' : 'Redone'}: ${res.outcome.summary}${extra}`
      } else {
        notice = `Nothing to ${action}.`
      }
      await Promise.all([loadOverview(), loadAudit(), loadDeleted()])
      if (showMarkdown) await loadAuditMarkdown()
      if (onMutated) await onMutated()
    } catch (e) {
      error = String(e.message || e)
    }
    auditBusy = false
  }

  async function doRestore(node) {
    if (!allowDebug || !node?.id) return
    restoringId = node.id
    lastRestoredId = ''
    error = ''
    notice = ''
    try {
      const res = await apiPost(`app/deleted/${encodeURIComponent(node.id)}/restore`, { ns })
      const out = res.outcome ?? {}
      const extra = out.note ? ` — ${out.note}` : ''
      notice = `Restored "${node.label}"${extra}`
      lastRestoredId = node.id
      await Promise.all([loadOverview(), loadDeleted()])
      if (onMutated) await onMutated()
    } catch (e) {
      error = String(e.message || e)
    }
    restoringId = ''
  }

  function originBadgeClass(origin) {
    if (origin === 'ai') return 'badge temporal'
    if (origin === 'undo') return 'badge proposed'
    if (origin === 'redo') return 'badge confirmed'
    return 'badge kind'
  }

  function roleBadgeClass(role) {
    if (role === 'assistant') return 'badge temporal'
    if (role === 'user') return 'badge kind'
    return 'badge'
  }

  // Reload automatically when namespace changes
  $effect(() => {
    const _ns = ns
    selectedKind = ''
    selectedDoc = null
    selectedThreadKey = ''
    messages = []
    auditScope = ''
    auditOrigin = ''
    showMarkdown = false
    auditMarkdown = ''
    lastRestoredId = ''
    notice = ''
    refreshAll()
  })
</script>

<div class="app-state-wrap">
  <div class="app-state-head">
    <div class="app-state-title">
      <h2>App State &amp; Trash</h2>
      <span class="badge">Schema v9 · isolated from knowledge graph</span>
      <span class="badge mono">ns: {ns}</span>
      {#if !allowDebug}
        <span class="badge" title="Restart epistia-view with --allow-debug to enable Undo/Redo and Restore actions">read-only</span>
      {/if}
    </div>
    <button class="ghost" onclick={refreshAll} disabled={loading}>
      {loading ? 'Refreshing…' : '↻ Refresh'}
    </button>
  </div>

  <!-- Summary Stat Tiles -->
  <div class="stat-grid app-stat-grid">
    <button
      type="button"
      class="stat-tile app-stat-btn"
      class:active={subtab === 'documents'}
      onclick={() => (subtab = 'documents')}
    >
      <div class="val">{overview?.total_documents ?? 0}</div>
      <div class="lbl">Documents · {overview?.document_kinds?.length ?? 0} kinds</div>
    </button>
    <button
      type="button"
      class="stat-tile app-stat-btn"
      class:active={subtab === 'threads'}
      onclick={() => (subtab = 'threads')}
    >
      <div class="val">{overview?.threads?.length ?? 0}</div>
      <div class="lbl">Threads · {overview?.total_messages ?? 0} msgs</div>
    </button>
    <button
      type="button"
      class="stat-tile app-stat-btn"
      class:active={subtab === 'audit'}
      onclick={() => (subtab = 'audit')}
    >
      <div class="val">{auditSummary?.total_events ?? 0}</div>
      <div class="lbl">
        Audit · {auditSummary?.can_undo ? 'Undo ✓' : 'Undo —'} / {auditSummary?.can_redo ? 'Redo ✓' : 'Redo —'}
      </div>
    </button>
    <button
      type="button"
      class="stat-tile app-stat-btn"
      class:active={subtab === 'trash'}
      onclick={() => (subtab = 'trash')}
    >
      <div class="val">{overview?.deleted_count ?? deletedTotal}</div>
      <div class="lbl">Trash · soft-deleted nodes</div>
    </button>
  </div>

  <!-- Sub-tabs -->
  <div class="app-subtabs">
    <button class:active={subtab === 'documents'} onclick={() => (subtab = 'documents')}>
      Documents ({overview?.total_documents ?? 0})
    </button>
    <button class:active={subtab === 'threads'} onclick={() => (subtab = 'threads')}>
      Threads ({overview?.threads?.length ?? 0})
    </button>
    <button class:active={subtab === 'audit'} onclick={() => (subtab = 'audit')}>
      Audit &amp; Undo/Redo ({auditSummary?.total_events ?? 0})
    </button>
    <button class:active={subtab === 'trash'} onclick={() => (subtab = 'trash')}>
      Trash ({overview?.deleted_count ?? deletedTotal})
    </button>
  </div>

  {#if error}
    <div class="app-banner err">{error}</div>
  {/if}
  {#if notice}
    <div class="app-banner ok">
      <span>{notice}</span>
      {#if lastRestoredId && onJumpNode}
        <button class="ghost" style="margin-left:10px" onclick={() => onJumpNode(lastRestoredId)}>
          Open in Graph →
        </button>
      {/if}
    </div>
  {/if}

  <!-- SUB-TAB 1: DOCUMENTS -->
  {#if subtab === 'documents'}
    <div class="app-split">
      <div class="app-pane left-pane">
        <div class="panel-head">
          <span>Document Kinds ({overview?.document_kinds?.length ?? 0})</span>
        </div>
        <div class="pane-scroll">
          {#if (overview?.document_kinds ?? []).length === 0}
            <div class="empty">
              No documents stored in <span class="mono">app_documents</span> for namespace <span class="mono">{ns}</span>.
            </div>
          {:else}
            <div class="kind-chips">
              {#each overview.document_kinds as k (k.kind)}
                <button
                  class="kind-chip"
                  class:selected={selectedKind === k.kind}
                  onclick={() => selectKind(k.kind)}
                >
                  <span class="mono">{k.kind}</span>
                  <span class="badge mono">{k.count}</span>
                </button>
              {/each}
            </div>

            <div class="pane-filter">
              <input bind:value={docFilter} placeholder="Filter keys, titles, body…" />
            </div>

            {#if docsLoading}
              <div class="empty">Loading documents…</div>
            {:else if filteredDocuments.length === 0}
              <div class="empty">No matching documents in kind <span class="mono">{selectedKind}</span>.</div>
            {:else}
              {#each filteredDocuments as d (`${d.kind}:${d.doc_key}`)}
                <div
                  class="hit"
                  class:selected={selectedDoc?.doc_key === d.doc_key && selectedDoc?.kind === d.kind}
                  onclick={() => (selectedDoc = d)}
                  role="button"
                  tabindex="0"
                  onkeydown={(e) => e.key === 'Enter' && (selectedDoc = d)}
                >
                  <div class="label mono">{d.doc_key}</div>
                  {#if d.title}
                    <div class="sub-line">{d.title}</div>
                  {/if}
                  <div class="meta">
                    <span class="mono muted-xs">{fmtTs(d.updated_at)}</span>
                  </div>
                </div>
              {/each}
            {/if}
          {/if}
        </div>
      </div>

      <div class="app-pane right-pane">
        <div class="panel-head">
          <span>{selectedDoc ? `${selectedDoc.kind} / ${selectedDoc.doc_key}` : 'Document Detail'}</span>
          {#if selectedDoc}
            <span class="mono muted-xs">updated {fmtTs(selectedDoc.updated_at)}</span>
          {/if}
        </div>
        <div class="pane-scroll">
          {#if selectedDoc}
            <div class="detail-block">
              {#if selectedDoc.title}
                <h3 class="doc-title">{selectedDoc.title}</h3>
              {/if}
              <div class="kv" style="margin-bottom:12px">
                <span class="k">kind</span><span class="mono">{selectedDoc.kind}</span>
                <span class="k">doc_key</span><span class="mono">{selectedDoc.doc_key}</span>
                <span class="k">updated_at</span><span class="mono">{selectedDoc.updated_at}</span>
              </div>

              {#if selectedDoc.body_text}
                <div class="section-title"><span>body_text</span></div>
                <pre class="code-box text-pre">{selectedDoc.body_text}</pre>
              {/if}

              <div class="section-title"><span>data_json</span></div>
              <pre class="code-box">{prettyJson(selectedDoc.data_json)}</pre>
            </div>
          {:else}
            <div class="empty" style="padding:36px">Select a document to inspect its text and JSON payload.</div>
          {/if}
        </div>
      </div>
    </div>

  <!-- SUB-TAB 2: THREADS & MESSAGES -->
  {:else if subtab === 'threads'}
    <div class="app-split">
      <div class="app-pane left-pane">
        <div class="panel-head">
          <span>Threads ({overview?.threads?.length ?? 0})</span>
        </div>
        <div class="pane-scroll">
          {#if (overview?.threads ?? []).length === 0}
            <div class="empty">
              No chat threads in <span class="mono">app_threads</span> for namespace <span class="mono">{ns}</span>.
            </div>
          {:else}
            {#each overview.threads as t (t.id)}
              <div
                class="hit"
                class:selected={selectedThreadKey === t.thread_key}
                onclick={() => selectThread(t.thread_key)}
                role="button"
                tabindex="0"
                onkeydown={(e) => e.key === 'Enter' && selectThread(t.thread_key)}
              >
                <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
                  <span class="label mono">{t.thread_key}</span>
                  <span class="badge mono">{t.message_count}</span>
                </div>
                {#if t.title}
                  <div class="sub-line">{t.title}</div>
                {/if}
                <div class="meta">
                  <span class="mono muted-xs">{fmtTs(t.updated_at)}</span>
                </div>
              </div>
            {/each}
          {/if}
        </div>
      </div>

      <div class="app-pane right-pane">
        <div class="panel-head">
          <span>{selectedThreadKey ? `Thread: ${selectedThreadKey}` : 'Messages'}</span>
          {#if selectedThreadKey}
            <span class="mono muted-xs">{messages.length} message(s)</span>
          {/if}
        </div>
        <div class="pane-scroll">
          {#if !selectedThreadKey}
            <div class="empty" style="padding:36px">Select a thread to read its ordered messages.</div>
          {:else if msgsLoading}
            <div class="empty">Loading messages…</div>
          {:else if messages.length === 0}
            <div class="empty">Thread <span class="mono">{selectedThreadKey}</span> has no messages.</div>
          {:else}
            <div class="msg-list">
              {#each messages as m (m.id)}
                <div class="card-item msg-card" class:msg-user={m.role === 'user'} class:msg-assistant={m.role === 'assistant'}>
                  <div class="msg-head">
                    <span class="mono muted-xs">#{m.seq}</span>
                    <span class={roleBadgeClass(m.role)}>{m.role}</span>
                    <span class="mono muted-xs">{fmtTs(m.created_at)}</span>
                    <span class="mono muted-xs" style="margin-left:auto" title="Message ID">{m.id.slice(0, 8)}</span>
                  </div>
                  <div class="msg-body">{m.content}</div>
                  {#if hasNonEmptyObj(m.meta_json)}
                    <details class="json-details">
                      <summary class="mono">meta_json ({Object.keys(m.meta_json).length} keys)</summary>
                      <pre class="code-box">{prettyJson(m.meta_json)}</pre>
                    </details>
                  {/if}
                </div>
              {/each}
            </div>
          {/if}
        </div>
      </div>
    </div>

  <!-- SUB-TAB 3: AUDIT & UNDO/REDO -->
  {:else if subtab === 'audit'}
    <div class="app-pane full-pane">
      <div class="audit-toolbar">
        <div class="undo-strip">
          <div class="undo-item">
            <span class="badge {auditSummary?.can_undo ? 'confirmed' : ''}">
              Undo: {auditSummary?.can_undo ? 'ready' : 'empty'}
            </span>
            {#if auditSummary?.undo_summary}
              <span class="muted-xs" title={auditSummary.undo_summary}>
                {auditSummary.undo_scope ? `[${auditSummary.undo_scope}] ` : ''}{auditSummary.undo_summary}
              </span>
            {/if}
          </div>
          <div class="undo-item">
            <span class="badge {auditSummary?.can_redo ? 'temporal' : ''}">
              Redo: {auditSummary?.can_redo ? 'ready' : 'empty'}
            </span>
            {#if auditSummary?.redo_summary}
              <span class="muted-xs" title={auditSummary.redo_summary}>
                {auditSummary.redo_scope ? `[${auditSummary.redo_scope}] ` : ''}{auditSummary.redo_summary}
              </span>
            {/if}
          </div>
        </div>

        <div class="audit-actions">
          {#if allowDebug}
            <button
              class="primary"
              disabled={auditBusy || !auditSummary?.can_undo}
              onclick={() => doUndoRedo('undo')}
              title={auditSummary?.undo_summary || 'Undo latest undoable event'}
            >
              ↶ Undo
            </button>
            <button
              disabled={auditBusy || !auditSummary?.can_redo}
              onclick={() => doUndoRedo('redo')}
              title={auditSummary?.redo_summary || 'Redo next undone event'}
            >
              ↷ Redo
            </button>
          {:else}
            <span class="muted-xs mono">Start with --allow-debug to trigger Undo/Redo</span>
          {/if}
        </div>
      </div>

      <form
        class="audit-filters"
        onsubmit={(e) => {
          e.preventDefault()
          loadAudit()
        }}
      >
        <input bind:value={auditScope} placeholder="Filter scope (e.g. data_model, step-1)…" />
        <select bind:value={auditOrigin} onchange={loadAudit}>
          <option value="">All origins</option>
          <option value="manual">manual</option>
          <option value="ai">ai</option>
          <option value="undo">undo</option>
          <option value="redo">redo</option>
        </select>
        <button type="submit" disabled={auditLoading}>Apply</button>
        <div style="flex:1"></div>
        <button type="button" class="ghost" onclick={loadAuditMarkdown} disabled={mdLoading}>
          {mdLoading ? 'Exporting…' : '⇩ Markdown Export'}
        </button>
      </form>

      {#if showMarkdown}
        <div class="md-box">
          <div class="panel-head">
            <span>Audit Markdown Export {auditScope.trim() ? `(scope: ${auditScope.trim()})` : '(all scopes)'}</span>
            <div style="display:flex;gap:6px">
              <button class="ghost" onclick={copyMarkdown}>{mdCopied ? '✓ Copied' : 'Copy'}</button>
              <button class="ghost" onclick={() => (showMarkdown = false)}>✕</button>
            </div>
          </div>
          <pre class="code-box text-pre" style="margin:0;border:none;border-radius:0">{auditMarkdown}</pre>
        </div>
      {/if}

      <div class="pane-scroll">
        {#if auditLoading}
          <div class="empty">Loading audit events…</div>
        {:else if auditEvents.length === 0}
          <div class="empty">
            No audit events in <span class="mono">app_audit_events</span> matching the active filter.
          </div>
        {:else}
          {#each auditEvents as ev (ev.id)}
            <div class="card-item audit-card" class:is-undone={Boolean(ev.undone_at)}>
              <div class="audit-row-head">
                <span class="mono muted-xs">#{ev.seq}</span>
                <strong class="mono" style="color:var(--text-strong)">{ev.action}</strong>
                <span class={originBadgeClass(ev.origin)}>{ev.origin}</span>
                <span class="badge mono">{ev.scope}</span>
                <span class="muted-xs">by <strong>{ev.actor}</strong></span>
                {#if ev.undone_at}
                  <span class="badge proposed">undone</span>
                {/if}
                {#if ev.redone_at && !ev.undone_at}
                  <span class="badge confirmed">redone</span>
                {/if}
                {#if ev.redo_invalidated}
                  <span class="badge rejected">redo invalidated</span>
                {/if}
                {#if !ev.undoable}
                  <span class="badge">non-undoable</span>
                {/if}
                <span class="mono muted-xs" style="margin-left:auto">{fmtTs(ev.created_at)}</span>
              </div>

              <div class="audit-summary">{ev.summary}</div>

              {#if (ev.target_ids ?? []).length > 0}
                <div class="target-row">
                  <span class="muted-xs">targets:</span>
                  {#each ev.target_ids as tid (tid)}
                    {#if onJumpNode}
                      <button type="button" class="target-pill mono" onclick={() => onJumpNode(tid)} title="Jump to node in Explore">
                        {tid.slice(0, 12)}
                      </button>
                    {:else}
                      <span class="badge mono">{tid.slice(0, 12)}</span>
                    {/if}
                  {/each}
                </div>
              {/if}

              <div class="audit-details-row">
                {#if (ev.before?.nodes?.length ?? 0) > 0 || (ev.before?.edges?.length ?? 0) > 0 || (ev.after?.nodes?.length ?? 0) > 0 || (ev.after?.edges?.length ?? 0) > 0}
                  <details class="json-details">
                    <summary class="mono">
                      GraphStateBundle: before ({ev.before?.nodes?.length ?? 0}n/{ev.before?.edges?.length ?? 0}e) → after ({ev.after?.nodes?.length ?? 0}n/{ev.after?.edges?.length ?? 0}e)
                    </summary>
                    <div class="bundle-grid">
                      <div>
                        <div class="muted-xs mono" style="margin-bottom:4px">before</div>
                        <pre class="code-box">{prettyJson(ev.before)}</pre>
                      </div>
                      <div>
                        <div class="muted-xs mono" style="margin-bottom:4px">after</div>
                        <pre class="code-box">{prettyJson(ev.after)}</pre>
                      </div>
                    </div>
                  </details>
                {/if}

                {#if hasNonEmptyObj(ev.meta_json)}
                  <details class="json-details">
                    <summary class="mono">meta_json ({Object.keys(ev.meta_json).length} keys)</summary>
                    <pre class="code-box">{prettyJson(ev.meta_json)}</pre>
                  </details>
                {/if}
              </div>
            </div>
          {/each}
        {/if}
      </div>
    </div>

  <!-- SUB-TAB 4: TRASH (SOFT-DELETED NODES) -->
  {:else if subtab === 'trash'}
    <div class="app-pane full-pane">
      <div class="panel-head">
        <span>Soft-Deleted Nodes ({deletedTotal})</span>
        <span class="muted-xs">
          Excluded from Explore, recall, query_nodes &amp; Ask · original slugs preserved without blocking new nodes
        </span>
      </div>
      <div class="pane-scroll">
        {#if deletedLoading}
          <div class="empty">Loading soft-deleted nodes…</div>
        {:else if deletedNodes.length === 0}
          <div class="empty" style="padding:36px">
            Trash is empty in namespace <span class="mono">{ns}</span>.
          </div>
        {:else}
          {#each deletedNodes as n (n.id)}
            <div class="card-item trash-card">
              <div class="trash-head">
                <strong style="color:var(--text-strong);font-size:13.5px">{n.label}</strong>
                <span class="badge kind">{n.kind}</span>
                <span class="badge">{n.layer || 'base'}</span>
                {#if n.slug}
                  <span class="badge mono" title="Preserved slug (auto-cleared on restore if taken by an active node)">slug: {n.slug}</span>
                {/if}
                <span class="mono muted-xs" style="margin-left:auto">deleted {fmtTs(n.deleted_at)}</span>
                {#if allowDebug}
                  <button
                    class="primary"
                    disabled={restoringId === n.id}
                    onclick={() => doRestore(n)}
                  >
                    {restoringId === n.id ? 'Restoring…' : '↺ Restore'}
                  </button>
                {/if}
              </div>

              {#if n.body}
                <div class="relbody" style="margin-top:6px;white-space:pre-wrap">{n.body}</div>
              {/if}

              <div class="meta" style="margin-top:6px;display:flex;gap:10px;align-items:center;flex-wrap:wrap">
                <span class="mono muted-xs">id: {n.id}</span>
                {#if !allowDebug}
                  <span class="muted-xs">Start with <span class="mono">--allow-debug</span> to restore</span>
                {/if}
              </div>

              {#if hasNonEmptyObj(n.props)}
                <details class="json-details">
                  <summary class="mono">props ({Object.keys(n.props).length} keys)</summary>
                  <pre class="code-box">{prettyJson(n.props)}</pre>
                </details>
              {/if}
            </div>
          {/each}
        {/if}
      </div>
    </div>
  {/if}
</div>

<style>
  .app-state-wrap {
    width: 100%;
    max-width: 1280px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 12px;
    height: 100%;
    min-height: 0;
  }

  .app-state-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }

  .app-state-title {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  .app-state-title h2 {
    margin: 0;
    font-size: 16px;
    font-weight: 700;
    color: var(--text-strong);
  }

  .app-stat-grid {
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }

  .app-stat-btn {
    cursor: pointer;
    text-align: left;
    transition: border-color 0.15s ease, transform 0.15s ease;
  }

  .app-stat-btn:hover {
    border-color: var(--border-strong);
  }

  .app-stat-btn.active {
    border-color: var(--accent);
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.25);
  }

  .app-subtabs {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    border-bottom: 1px solid var(--border);
    padding-bottom: 8px;
  }

  .app-subtabs button {
    background: var(--panel2);
    border: 1px solid var(--border);
    color: var(--muted);
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
  }

  .app-subtabs button:hover {
    color: var(--text-strong);
  }

  .app-subtabs button.active {
    background: rgba(56, 189, 248, 0.14);
    border-color: var(--accent);
    color: var(--text-strong);
    font-weight: 600;
  }

  .app-banner {
    padding: 8px 12px;
    border-radius: 8px;
    font-size: 12.5px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }

  .app-banner.err {
    background: rgba(251, 113, 133, 0.14);
    border: 1px solid rgba(251, 113, 133, 0.35);
    color: #fecdd3;
  }

  .app-banner.ok {
    background: rgba(74, 222, 128, 0.12);
    border: 1px solid rgba(74, 222, 128, 0.32);
    color: #bbf7d0;
  }

  .app-split {
    display: grid;
    grid-template-columns: 320px 1fr;
    gap: 12px;
    flex: 1;
    min-height: 420px;
  }

  .app-pane {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
  }

  .full-pane {
    flex: 1;
    min-height: 420px;
  }

  .pane-scroll {
    padding: 12px;
    overflow-y: auto;
    flex: 1;
    min-height: 0;
  }

  .kind-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 10px;
  }

  .kind-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 8px;
    border-radius: 7px;
    background: var(--panel2);
    border: 1px solid var(--border);
    color: var(--text);
    font-size: 12px;
    cursor: pointer;
  }

  .kind-chip.selected {
    border-color: var(--accent);
    background: rgba(56, 189, 248, 0.14);
  }

  .pane-filter {
    margin-bottom: 10px;
  }

  .pane-filter input {
    width: 100%;
  }

  .sub-line {
    font-size: 12px;
    color: var(--text);
    margin-top: 2px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .muted-xs {
    font-size: 11px;
    color: var(--muted);
  }

  .doc-title {
    margin: 0 0 10px;
    font-size: 15px;
    color: var(--text-strong);
  }

  .code-box {
    background: rgba(5, 8, 17, 0.72);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11.5px;
    line-height: 1.5;
    color: #cbd5e1;
    overflow-x: auto;
    max-height: 360px;
    margin: 6px 0 0;
  }

  .text-pre {
    white-space: pre-wrap;
    word-break: break-word;
    font-family: inherit;
    font-size: 12.5px;
    color: var(--text);
  }

  .msg-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .msg-card {
    margin-bottom: 0;
  }

  .msg-user {
    border-left: 3px solid var(--accent);
  }

  .msg-assistant {
    border-left: 3px solid var(--teal);
  }

  .msg-head {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 6px;
  }

  .msg-body {
    white-space: pre-wrap;
    word-break: break-word;
    color: var(--text-strong);
    line-height: 1.5;
  }

  .json-details {
    margin-top: 8px;
  }

  .json-details summary {
    cursor: pointer;
    font-size: 11.5px;
    color: var(--accent);
    user-select: none;
  }

  .audit-toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    background: var(--panel2);
    flex-wrap: wrap;
  }

  .undo-strip {
    display: flex;
    gap: 16px;
    flex-wrap: wrap;
    align-items: center;
  }

  .undo-item {
    display: flex;
    align-items: center;
    gap: 6px;
    max-width: 420px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .audit-actions {
    display: flex;
    gap: 8px;
    align-items: center;
  }

  .audit-filters {
    display: flex;
    gap: 8px;
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    align-items: center;
    flex-wrap: wrap;
  }

  .audit-filters input {
    min-width: 220px;
  }

  .md-box {
    border-bottom: 1px solid var(--border);
    background: rgba(5, 8, 17, 0.85);
  }

  .audit-card.is-undone {
    opacity: 0.72;
  }

  .audit-row-head {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }

  .audit-summary {
    margin-top: 6px;
    color: var(--text-strong);
    line-height: 1.45;
  }

  .target-row {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    margin-top: 6px;
  }

  .target-pill {
    padding: 2px 7px;
    font-size: 11px;
    border-radius: 6px;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.28);
    color: var(--accent);
    cursor: pointer;
  }

  .target-pill:hover {
    background: rgba(56, 189, 248, 0.22);
  }

  .bundle-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-top: 6px;
  }

  .trash-head {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  @media (max-width: 900px) {
    .app-stat-grid {
      grid-template-columns: repeat(2, 1fr);
    }
    .app-split,
    .bundle-grid {
      grid-template-columns: 1fr;
    }
  }
</style>
