<script>
  import { apiPost } from './api.js'
  import GraphPanel, { orbSvgDataUri } from './GraphPanel.svelte'

  let {
    ns = '',
    hasJudge = false,
    allowDebug = false,
    defaultMargin = 0.2,
    layers = [],
    enabledLayers = [],
    onToggleLayer = () => {},
    onJumpNode = () => {},
    onOpenDecision = () => {},
  } = $props()

  function cleanMargin(v, fallback = 0.2) {
    if (v === '' || v == null) return fallback
    const n = Number(v)
    if (!Number.isFinite(n)) return fallback
    return Math.round(Math.min(0.5, Math.max(0, n)) * 10000) / 10000
  }

  let question = $state('')
  let askMode = $state('auto') // 'auto' | 'list_matching' | 'choice' | 'atomic_claim' | 'negated_claim'
  let predicateTemplate = $state('')
  let asOf = $state('')
  let margin = $state(0.2)
  let marginTouched = $state(false)
  let lastDefaultMargin = $state(null)
  let narrate = $state(true)
  let autoMaterialize = $state(false)
  let materializeBusy = $state(false)
  let materializeMsg = $state('')
  let busy = $state(false)
  let error = $state('')
  let response = $state(null)
  let recent = $state([])

  $effect(() => {
    const dm = cleanMargin(defaultMargin, 0.2)
    if (dm !== lastDefaultMargin) {
      lastDefaultMargin = dm
      if (!marginTouched) {
        margin = dm
      }
    }
  })

  function fmtP(p) {
    return p == null ? '—' : Number(p).toFixed(3)
  }

  function statusTone(st) {
    switch (st) {
      case 'confident':
      case 'supported':
      case 'supported_within_known_graph':
        return 'confirmed'
      case 'uncertain':
      case 'open_world_unproven':
      case 'none_relevant':
      case 'no_evidence':
        return 'proposed'
      case 'refuted':
      case 'counterexample_found':
      case 'conflicting':
        return 'rejected'
      default:
        return ''
    }
  }

  async function runAsk(ev) {
    if (ev) ev.preventDefault()
    const q = question.trim()
    if (!q) return
    busy = true
    error = ''
    try {
      const layerFilter =
        layers.length > 1 && enabledLayers.length > 0 && enabledLayers.length < layers.length
          ? enabledLayers
          : undefined
      const resolvedMargin = cleanMargin(margin, cleanMargin(defaultMargin, 0.2))
      margin = resolvedMargin
      const res = await apiPost('ask', {
        question: q,
        ns,
        mode: askMode,
        predicate_template: askMode === 'list_matching' ? (predicateTemplate.trim() || undefined) : undefined,
        as_of: asOf.trim() || undefined,
        layers: layerFilter,
        margin: resolvedMargin,
        narrate: (askMode === 'auto' || askMode === 'global_summary') ? narrate : false,
        surface_unmaterialized: true,
        auto_materialize: allowDebug && autoMaterialize,
      })
      response = res
      materializeMsg = ''
      recent = [q, ...recent.filter((x) => x !== q)].slice(0, 8)
    } catch (e) {
      error = String(e.message || e)
    }
    busy = false
  }

  async function materializeAndReask(nodeIds) {
    if (!allowDebug || !nodeIds?.length || materializeBusy) return
    materializeBusy = true
    error = ''
    materializeMsg = ''
    try {
      const targetLayer =
        enabledLayers.find((l) => l !== 'base' && l !== 'summaries') || 'knowledge'
      const rep = await apiPost('materialize', {
        ns,
        node_ids: nodeIds,
        target_layer: targetLayer,
        entail: true,
      })
      const nMat = rep?.report?.nodes_materialized ?? 0
      const nSkip = rep?.report?.nodes_skipped_unchanged ?? 0
      materializeMsg = `Materialized ${nMat} source(s) into '${targetLayer}'${nSkip ? ` (${nSkip} unchanged)` : ''}. Re-running query…`
      await runAsk()
    } catch (e) {
      error = String(e.message || e)
    }
    materializeBusy = false
  }

  let askRes = $derived(response?.result ?? null)
  let data = $derived(askRes?.data ?? {})
  let matches = $derived(data?.matches ?? [])
  let evidenceSeeds = $derived(data?.seeds ?? [])
  let unmaterializedCandidates = $derived(
    response?.unmaterialized_candidates ?? data?.unmaterialized_candidates ?? []
  )
  let autoMaterialized = $derived(response?.auto_materialized ?? null)
  let uncertain = $derived(data?.uncertain ?? [])
  let lowLeads = $derived(data?.low_confidence_leads ?? [])
  let topAnswers = $derived(data?.top_answers ?? [])
  let subjectChecks = $derived(askRes?.subject_checks ?? [])
  let counterexamples = $derived(askRes?.counterexamples ?? [])
  let symbolicGroups = $derived(data?.groups ?? [])
  let symbolicCounts = $derived(data?.counts ?? [])
  let symbolicMissing = $derived(data?.nodes ?? [])
  let globalSummaries = $derived(data?.summaries ?? [])

  let askMotivateBusy = $state(false)
  let askMotivation = $state(null)
  let askMotivationErr = $state('')

  async function motivateAskDecision() {
    const did = askRes?.decision_ids?.[askRes.decision_ids.length - 1]
    if (!did) return
    askMotivateBusy = true
    askMotivation = null
    askMotivationErr = ''
    try {
      const res = await apiPost('explain', { ns, decision_id: did, motivate: true })
      askMotivation = res
    } catch (e) {
      askMotivationErr = String(e.message || e)
    }
    askMotivateBusy = false
  }
</script>

<main>
  <!-- LEFT: Ask Controls + Answer List -->
  <aside>
    <div class="panel-head">
      <span>✦ Ask Studio (epistia-ask)</span>
    </div>
    <div class="panel-body">
      <form class="ask-form" onsubmit={runAsk} novalidate>
        <textarea
          bind:value={question}
          rows="3"
          placeholder="Ask anything — single answer, plural list ('which systems use…'), negation, or universal check…"
          onkeydown={(e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) runAsk() }}
        ></textarea>

        <div class="ask-row">
          <select bind:value={askMode} title="Query routing mode" style="flex:1">
            <option value="auto">Auto (NL Router)</option>
            <option value="evidence_pack">Evidence Pack (Fast)</option>
            <option value="list_matching">Multi-Answer List</option>
            <option value="choice">Single Winner (P2)</option>
            <option value="global_summary">Global Summary (Themes)</option>
            <option value="atomic_claim">Verify Claim (atomic)</option>
            <option value="negated_claim">Verify Negation</option>
          </select>
          <button class="primary" type="submit" disabled={busy || !question.trim()}>
            {busy ? 'Thinking…' : 'Ask'}
          </button>
        </div>

        {#if askMode === 'list_matching'}
          <input
            bind:value={predicateTemplate}
            placeholder="Optional predicate: {'{subject}'} uses PPR"
          />
        {/if}

        <div class="ask-opts">
          <label class="field" style="flex:1">
            <span>⏱ As of date</span>
            <input type="date" bind:value={asOf} />
          </label>
          <label class="field" style="width:78px">
            <span>Margin</span>
            <input type="number" bind:value={margin} oninput={() => { marginTouched = true }} step="0.01" min="0" max="0.5" />
          </label>
        </div>

        {#if layers.length > 1}
          <div class="ask-layers">
            <span class="ask-layers-lbl">◫ Layers</span>
            <div class="ask-layer-chips">
              {#each layers as l (l.name)}
                <button
                  type="button"
                  class="layer-chip"
                  class:active={enabledLayers.includes(l.name)}
                  onclick={() => onToggleLayer(l.name)}
                  title={l.description || `${l.label} (${l.node_count} nodes, ${l.edge_count} edges)`}
                >
                  <span class="dot" style="background:{l.color || (l.name === 'base' ? '#60a5fa' : '#f59e0b')}"></span>
                  <span>{l.label}</span>
                  {#if l.readonly}<span title="Read-only layer">🔒</span>{/if}
                </button>
              {/each}
            </div>
          </div>
        {/if}

        {#if askMode === 'auto' || askMode === 'global_summary'}
          <label class="tb-check" style="padding-left:0">
            <input type="checkbox" bind:checked={narrate} />
            Natural-language summary (D6 narrate)
          </label>
        {/if}

        {#if allowDebug}
          <label class="tb-check" style="padding-left:0" title="Automatically materialize up to 3 matching deferred base sources and re-run Ask once">
            <input type="checkbox" bind:checked={autoMaterialize} />
            Auto-materialize deferred sources
          </label>
        {/if}
      </form>

      {#if !hasJudge}
        <div class="empty">No judge configured — only symbolic SQL checks can run without a judge.</div>
      {/if}

      {#if error}
        <div class="job-err" style="margin-top:8px">{error}</div>
      {/if}

      {#if materializeMsg}
        <div class="note" style="margin-top:8px;color:#38bdf8">{materializeMsg}</div>
      {/if}

      {#if autoMaterialized}
        <div class="card-item" style="margin-top:8px;border-color:rgba(16,185,129,0.45)">
          <div style="font-size:11.5px;color:#34d399;font-weight:600">
            ✦ Auto-materialized {autoMaterialized.report?.nodes_materialized ?? autoMaterialized.node_ids?.length ?? 0} deferred source(s) → '{autoMaterialized.target_layer}'
          </div>
        </div>
      {/if}

      {#if unmaterializedCandidates.length > 0}
        <div class="card-item" style="margin-top:8px;border-color:rgba(245,158,11,0.5);background:rgba(245,158,11,0.06)">
          <div style="display:flex;align-items:center;gap:6px;justify-content:space-between;margin-bottom:6px">
            <span style="font-size:11.5px;font-weight:600;color:#fbbf24">
              ⏳ Deferred sources ({unmaterializedCandidates.length})
            </span>
            {#if allowDebug}
              <button
                class="ghost"
                style="padding:2px 8px;font-size:11px;border-color:rgba(245,158,11,0.5);color:#fbbf24"
                disabled={materializeBusy || busy}
                onclick={() => materializeAndReask(unmaterializedCandidates.slice(0, 3).map((c) => c.node_id))}
              >
                {materializeBusy ? 'Materializing…' : 'Materialize & re-ask'}
              </button>
            {/if}
          </div>
          {#each unmaterializedCandidates as uc (uc.node_id)}
            <div style="display:flex;align-items:center;gap:6px;padding:4px 0;border-top:1px solid rgba(148,163,184,0.12)">
              <div
                style="flex:1;min-width:0;cursor:pointer"
                onclick={() => onJumpNode(uc.node_id)}
                role="button"
                tabindex="0"
                onkeydown={(e) => e.key === 'Enter' && onJumpNode(uc.node_id)}
              >
                <div style="font-size:11.5px;font-weight:500;color:var(--text-strong);overflow:hidden;text-overflow:ellipsis;white-space:nowrap">
                  {uc.label}
                </div>
                <div class="mono" style="font-size:10px;color:var(--muted)">
                  {uc.triage_tier}{#if uc.triage_p != null} · p {fmtP(uc.triage_p)}{/if}{#if uc.triage_reason} · {uc.triage_reason}{/if}
                </div>
              </div>
              {#if allowDebug}
                <button
                  class="ghost"
                  style="padding:2px 6px;font-size:10.5px"
                  disabled={materializeBusy || busy}
                  onclick={() => materializeAndReask([uc.node_id])}
                >
                  Deepen
                </button>
              {/if}
            </div>
          {/each}
        </div>
      {/if}

      {#if recent.length > 0 && !askRes}
        <div class="section-title"><span>Recent questions</span></div>
        {#each recent as rq}
          <div
            class="card-item clickable"
            onclick={() => { question = rq; runAsk() }}
            role="button"
            tabindex="0"
            onkeydown={(e) => { if (e.key === 'Enter') { question = rq; runAsk() } }}
          >
            {rq}
          </div>
        {/each}
      {/if}

      {#if askRes}
        {#if evidenceSeeds.length > 0}
          <div class="section-title">
            <span style="color:var(--accent)">Evidence Seeds ({evidenceSeeds.length})</span>
          </div>
          {#each evidenceSeeds as s (s.id)}
            <div
              class="hit"
              onclick={() => onJumpNode(s.id)}
              role="button"
              tabindex="0"
              onkeydown={(e) => e.key === 'Enter' && onJumpNode(s.id)}
            >
              <div class="hub-row">
                <img class="mini-orb" src={orbSvgDataUri(s.kind || 'topic', 'normal')} alt="" />
                <div class="label">{s.label}</div>
              </div>
              <div class="meta">
                <span class="badge kind">{s.kind}</span>
                <span class="badge">{s.layer}</span>
                {#if s.recall_score != null}<span class="badge mono">score {fmtP(s.recall_score)}</span>{/if}
              </div>
            </div>
          {/each}
        {/if}

        {#if matches.length > 0}
          <div class="section-title">
            <span style="color:var(--ok)">Matched ({matches.length})</span>
          </div>
          {#each matches as m (m.node_id)}
            <div
              class="hit"
              onclick={() => onJumpNode(m.node_id)}
              role="button"
              tabindex="0"
              onkeydown={(e) => e.key === 'Enter' && onJumpNode(m.node_id)}
            >
              <div class="hub-row">
                <img class="mini-orb" src={orbSvgDataUri(m.kind || 'topic', 'winner')} alt="" />
                <div class="label">{m.label}</div>
              </div>
              <div class="meta">
                <span class="badge confirmed">p {fmtP(m.p_true)}</span>
                {#if m.hops != null}<span class="badge mono">{m.hops} hop{m.hops === 1 ? '' : 's'}</span>{/if}
                {#if m.via}<span class="badge">{m.via}</span>{/if}
              </div>
            </div>
          {/each}
        {/if}

        {#if topAnswers.length > 0}
          <div class="section-title"><span>Top candidates ({topAnswers.length})</span></div>
          {#each topAnswers as a (a.id)}
            <div
              class="hit"
              onclick={() => a.id !== 'none' && onJumpNode(a.id)}
              role="button"
              tabindex="0"
              onkeydown={(e) => e.key === 'Enter' && a.id !== 'none' && onJumpNode(a.id)}
            >
              <div class="hub-row">
                {#if a.id !== 'none'}
                  <img class="mini-orb" src={orbSvgDataUri(a.kind || 'topic', data?.winner?.id === a.id ? 'winner' : 'normal')} alt="" />
                {/if}
                <div class="label">{a.label || a.id}</div>
              </div>
              <div class="meta">
                <span class="badge {data?.winner?.id === a.id ? 'confirmed' : 'mono'}">p {fmtP(a.probability)}</span>
              </div>
            </div>
          {/each}
        {/if}

        {#if uncertain.length > 0}
          <div class="section-title">
            <span style="color:var(--warn)">Uncertain ({uncertain.length})</span>
          </div>
          {#each uncertain as u (u.node_id)}
            <div
              class="hit"
              onclick={() => onJumpNode(u.node_id)}
              role="button"
              tabindex="0"
              onkeydown={(e) => e.key === 'Enter' && onJumpNode(u.node_id)}
            >
              <div class="label">{u.label}</div>
              <div class="meta">
                <span class="badge proposed">p {fmtP(u.p_true)}</span>
                <span class="badge mono">margin {fmtP(u.margin)}</span>
              </div>
            </div>
          {/each}
        {/if}

        {#if lowLeads.length > 0}
          <div class="section-title">
            <span style="color:#f59e0b">Weak leads · low confidence ({lowLeads.length})</span>
          </div>
          {#each lowLeads as lead (lead.id)}
            <div
              class="hit"
              onclick={() => onJumpNode(lead.id)}
              role="button"
              tabindex="0"
              onkeydown={(e) => e.key === 'Enter' && onJumpNode(lead.id)}
            >
              <div class="label">{lead.label || lead.id}</div>
              <div class="meta">
                <span class="badge proposed">low confidence</span>
                <span class="badge mono">eff p {fmtP(lead.effective_p)}</span>
                {#if lead.min_edge_p != null}<span class="badge mono">edge {fmtP(lead.min_edge_p)}</span>{/if}
              </div>
            </div>
          {/each}
        {/if}

        {#if globalSummaries.length > 0}
          <div class="section-title">
            <span style="color:#10b981">Community Summaries ({globalSummaries.length} / {data?.total_summaries ?? globalSummaries.length})</span>
          </div>
          {#each globalSummaries as gs (gs.node_id)}
            <div
              class="hit"
              onclick={() => gs.node_id && onJumpNode(gs.node_id)}
              role="button"
              tabindex="0"
              onkeydown={(e) => e.key === 'Enter' && gs.node_id && onJumpNode(gs.node_id)}
            >
              <div class="hub-row">
                <img class="mini-orb" src={orbSvgDataUri('summary', gs.matched_query ? 'winner' : 'normal')} alt="" />
                <div class="label">{gs.title}</div>
              </div>
              <div class="note" style="margin-top:4px;font-size:11.5px;line-height:1.4">
                {gs.summary}
              </div>
              <div class="meta">
                <span class="badge {gs.level >= 1 ? 'temporal' : 'mono'}">{gs.level >= 1 ? 'L1 Theme' : 'L0 Cluster'}</span>
                {#if gs.p_relevant != null}
                  <span class="badge {gs.relevance === 'uncertain' ? 'proposed' : 'confirmed'}">rel {fmtP(gs.p_relevant)}</span>
                {/if}
                {#if gs.faithfulness_p != null}
                  <span class="badge mono" title="Build-time Kev P1 faithfulness score">faith {fmtP(gs.faithfulness_p)}</span>
                {/if}
                {#if gs.member_count}
                  <span class="badge">{gs.member_count} nodes</span>
                {/if}
              </div>
            </div>
          {/each}
        {/if}

        {#if counterexamples.length > 0}
          <div class="section-title">
            <span style="color:var(--bad)">Counterexamples ({counterexamples.length})</span>
          </div>
          {#each counterexamples as ce, idx (idx)}
            <div
              class="hit"
              onclick={() => ce.node_id && onJumpNode(ce.node_id)}
              role="button"
              tabindex="0"
              onkeydown={(e) => e.key === 'Enter' && ce.node_id && onJumpNode(ce.node_id)}
            >
              <div class="label">{ce.label || ce.claim || JSON.stringify(ce)}</div>
              {#if ce.p_true != null}
                <div class="meta"><span class="badge rejected">p {fmtP(ce.p_true)}</span></div>
              {/if}
            </div>
          {/each}
        {/if}
      {/if}
    </div>
  </aside>

  <!-- CENTER: Verdict Banner + Glowing Evidence Subgraph -->
  <section class="center">
    {#if askRes}
      <div class="ask-banner">
        <div class="ask-banner-head">
          <span class="badge {statusTone(askRes.status)}" style="font-size:11.5px;padding:3px 10px">
            {askRes.status}
          </span>
          <span class="badge profile">plan: {askRes.plan?.kind ?? 'unknown'}</span>
          {#if data?.certainty && data.certainty !== 'confirmed' && data.certainty !== 'none'}
            <span class="badge proposed">{data.certainty}</span>
          {/if}
          {#if data?.effective_probability != null && data?.min_edge_p != null}
            <span class="badge mono" title="Weak-link combined answer & edge probability">
              eff p {fmtP(data.effective_probability)} (edge {fmtP(data.min_edge_p)})
            </span>
          {/if}
          {#if askRes.plan?.as_of}
            <span class="badge temporal">⏱ as of {askRes.plan.as_of}</span>
          {/if}
          {#if askRes.decision_ids?.length > 0}
            <button
              type="button"
              class="tb-btn"
              style="padding:2px 8px;font-size:10.5px"
              disabled={askMotivateBusy}
              onclick={motivateAskDecision}
              title="Ask the configured LLM to motivate this probability score from Kev's logged evidence"
            >
              {askMotivateBusy ? 'Motivating…' : 'Why this score?'}
            </button>
          {/if}
          <div style="flex:1"></div>
          <span class="mono" style="color:var(--muted)">
            {response.graph_nodes} nodes · {response.graph_edges} edges
          </span>
        </div>
        <div class="ask-reason">{askRes.reason}</div>
        {#if askRes.narration}
          <div class="ask-narration">{askRes.narration}</div>
        {/if}
        {#if askMotivation || askMotivationErr}
          <div style="margin-top:8px;padding:8px 10px;border-radius:8px;background:rgba(15,23,42,0.82);border:1px solid rgba(56,189,248,0.3);font-size:12px">
            {#if askMotivationErr}
              <div style="color:#fb7185">{askMotivationErr}</div>
            {:else if askMotivation.motivation?.text}
              <div style="color:#f8fafc;line-height:1.45">{askMotivation.motivation.text}</div>
              <div class="mono" style="margin-top:4px;font-size:10px;color:#64748b">score motivation via {askMotivation.motivation.model}</div>
            {:else if askMotivation.motivation_error}
              <div style="color:#fbbf24">LLM motivation unavailable: {askMotivation.motivation_error}</div>
            {/if}
          </div>
        {/if}
      </div>

      <div class="graphwrap">
        {#if response.graph_nodes > 0}
          <GraphPanel
            elements={response.elements}
            layout="cose"
            showEdgeLabels={true}
            onSelect={onJumpNode}
            onFocus={onJumpNode}
            onEdgeTap={onJumpNode}
          />
        {:else}
          <div class="empty" style="padding:36px">
            No subgraph nodes to visualize for this result (see verdict &amp; details on the right).
          </div>
        {/if}
      </div>
    {:else}
      <div class="ask-empty-hero">
        <div class="ask-hero-orb"></div>
        <h2>Ask the Knowledge Graph</h2>
        <p>
          Supports single-winner lookup, plural multi-answer lists (<span class="mono">list_matching</span> + multi-hop bridges), negations with open-world honesty, universal checks, and bi-temporal <span class="mono">as_of</span> queries.
        </p>
        <div class="ask-examples">
          <button class="chip" onclick={() => { question = 'Which methods or frameworks use Personalized PageRank?'; runAsk() }}>
            Which methods use Personalized PageRank?
          </button>
          <button class="chip" onclick={() => { question = 'Which systems were evaluated on LOCOMO?'; runAsk() }}>
            Which systems were evaluated on LOCOMO?
          </button>
          <button class="chip" onclick={() => { question = 'Which framework uses Leiden community detection?'; runAsk() }}>
            Which framework uses Leiden community detection?
          </button>
        </div>
      </div>
    {/if}
  </section>

  <!-- RIGHT: Audit Trail, Plan, Symbolic Tables & Decisions -->
  <aside class="right">
    <div class="panel-head"><span>Evidence &amp; Audit Trail</span></div>
    <div class="panel-body">
      {#if askRes}
        <div class="section-title"><span>Executed Plan</span></div>
        <pre class="job-log" style="max-height:150px">{JSON.stringify(askRes.plan, null, 2)}</pre>

        {#if data?.winner}
          <div class="section-title"><span>Winner</span></div>
          <div class="card-item">
            <div class="kv">
              <span class="k">label</span><strong style="color:var(--ok)">{data.winner.label || data.winner.id}</strong>
              <span class="k">probability</span><span class="mono">{fmtP(data.winner.probability)}</span>
              {#if data.margin != null}<span class="k">margin</span><span class="mono">{fmtP(data.margin)}</span>{/if}
              {#if data.p_none != null}<span class="k">p(none)</span><span class="mono">{fmtP(data.p_none)}</span>{/if}
            </div>
          </div>
        {/if}

        {#if subjectChecks.length > 0}
          <div class="section-title"><span>Subject checks ({subjectChecks.length})</span></div>
          {#each subjectChecks as sc (sc.node_id + sc.claim)}
            <div class="card-item clickable" onclick={() => onJumpNode(sc.node_id)} role="button" tabindex="0" onkeydown={(e) => e.key === 'Enter' && onJumpNode(sc.node_id)}>
              <div style="display:flex;gap:6px;align-items:center;justify-content:space-between">
                <strong style="color:var(--text-strong)">{sc.label}</strong>
                <span class="badge {statusTone(sc.status)}">{sc.status} · {fmtP(sc.p_true)}</span>
              </div>
              <div class="relbody">{sc.claim}</div>
            </div>
          {/each}
        {/if}

        {#if symbolicGroups.length > 0}
          <div class="section-title"><span>Shared targets ({symbolicGroups.length})</span></div>
          {#each symbolicGroups as g, idx (idx)}
            <div class="card-item">
              <strong style="color:var(--accent)">{g.target_label || g.target_id}</strong>
              <div class="relbody">via <span class="mono">{g.relation}</span> ← {(g.sources ?? []).map((s) => s.label || s.id).join(', ')}</div>
            </div>
          {/each}
        {/if}

        {#if symbolicCounts.length > 0}
          <div class="section-title"><span>Relation counts ({symbolicCounts.length})</span></div>
          <div class="card-item">
            <div class="kv">
              {#each symbolicCounts as rc}
                <span class="k">{rc.relation}</span>
                <span class="mono" style="text-align:right;color:var(--text-strong)">{rc.edge_count} edges</span>
              {/each}
            </div>
          </div>
        {/if}

        {#if symbolicMissing.length > 0}
          <div class="section-title"><span>Nodes missing relation ({symbolicMissing.length})</span></div>
          {#each symbolicMissing as n (n.id)}
            <div class="card-item clickable" onclick={() => onJumpNode(n.id)} role="button" tabindex="0" onkeydown={(e) => e.key === 'Enter' && onJumpNode(n.id)}>
              <strong>{n.label}</strong> <span class="badge">{n.kind}</span>
            </div>
          {/each}
        {/if}

        {#if (askRes.decision_ids ?? []).length > 0}
          <div class="section-title"><span>Judge decisions ({askRes.decision_ids.length})</span></div>
          {#each askRes.decision_ids as did (did)}
            <div
              class="card-item clickable mono"
              onclick={() => onOpenDecision(did)}
              role="button"
              tabindex="0"
              onkeydown={(e) => e.key === 'Enter' && onOpenDecision(did)}
            >
              <span style="color:var(--accent)">{did.slice(0, 14)}… ↗</span>
              <span style="color:var(--muted);margin-left:6px">inspect &amp; replay</span>
            </div>
          {/each}
        {/if}

        {#if askRes.telemetry}
          <div class="section-title"><span>Telemetry</span></div>
          <div class="card-item">
            <div class="kv">
              {#if askRes.telemetry.duration_ms != null}
                <span class="k">duration</span><span class="mono">{askRes.telemetry.duration_ms} ms</span>
              {/if}
              {#if askRes.telemetry.judge_calls != null}
                <span class="k">judge calls</span><span class="mono">{askRes.telemetry.judge_calls}</span>
              {/if}
            </div>
          </div>
        {/if}
      {:else}
        <div class="empty">Run a question to inspect the typed QueryPlan, calibrated probabilities, and replayable decision trail.</div>
      {/if}
    </div>
  </aside>
</main>
