<script>
  import { onMount } from 'svelte'
  import { api, apiPost } from './api.js'

  let {
    ns = '',
    allowDebug = false,
    onMutated = () => {},
    onOpenDecision = () => {},
  } = $props()

  let health = $state(null)
  let contradictions = $state([])
  let report = $state(null)
  let error = $state('')

  // Link variants state
  let varThreshold = $state(0.70)
  let varCosine = $state(0.45)
  let varBusy = $state(false)
  let varResult = $state(null)

  // Cluster relations state
  let clCosine = $state(0.78)
  let clTagThresh = $state(0.85)
  let clBusy = $state(false)
  let clResult = $state(null)

  // Entail pending state
  let entailContradictions = $state(false)
  let entailConc = $state(2)
  let entailBusy = $state(false)
  let entailResult = $state(null)

  // Community summaries overlay layer state
  let sumMinSize = $state(3)
  let sumMaxSize = $state(35)
  let sumResolution = $state(1.0)
  let sumIncludeTentative = $state(false)
  let sumBuildHierarchy = $state(true)
  let sumIncremental = $state(true)
  let sumVerifyFaithfulness = $state(true)
  let sumConcurrency = $state(0) // 0 = auto (1 local, 4 cloud)
  let sumUseLlm = $state(true)
  let sumBusy = $state(false)
  let sumResult = $state(null)

  let resBusyId = $state(null)

  function fmtP(p) {
    return p == null ? '—' : Number(p).toFixed(3)
  }

  async function refreshAll() {
    if (!ns) return
    error = ''
    try {
      const [h, c, r] = await Promise.all([
        api('maintenance/health', { ns }),
        api('maintenance/contradictions', { ns }),
        api('manage/report').catch(() => null),
      ])
      health = h
      contradictions = c?.contradictions ?? []
      report = r && !r.error ? r : null
    } catch (e) {
      error = String(e.message || e)
    }
  }

  let lastNs = ''
  $effect(() => {
    if (ns && ns !== lastNs) {
      lastNs = ns
      varResult = null
      clResult = null
      entailResult = null
      sumResult = null
      refreshAll()
    }
  })

  async function runLinkVariants(dryRun) {
    varBusy = true
    error = ''
    try {
      varResult = await apiPost('maintenance/link-variants', {
        ns,
        dry_run: dryRun,
        threshold: Number(varThreshold),
        cosine_threshold: Number(varCosine),
      })
      if (!dryRun) {
        await refreshAll()
        onMutated()
      }
    } catch (e) {
      error = String(e.message || e)
    }
    varBusy = false
  }

  async function runClusterRelations() {
    clBusy = true
    error = ''
    try {
      clResult = await apiPost('maintenance/cluster-relations', {
        ns,
        cosine_threshold: Number(clCosine),
        tag_threshold: Number(clTagThresh),
      })
      await refreshAll()
      onMutated()
    } catch (e) {
      error = String(e.message || e)
    }
    clBusy = false
  }

  async function runEntailPending() {
    entailBusy = true
    error = ''
    try {
      entailResult = await apiPost('maintenance/entail-pending', {
        ns,
        check_contradictions: entailContradictions,
        concurrency: Number(entailConc),
      })
      await refreshAll()
      onMutated()
    } catch (e) {
      error = String(e.message || e)
    }
    entailBusy = false
  }

  async function runBuildSummaries() {
    sumBusy = true
    error = ''
    try {
      sumResult = await apiPost('maintenance/build-summaries', {
        ns,
        source_layers: ['base'],
        target_layer: 'summaries',
        min_community_size: Number(sumMinSize),
        max_community_size: Number(sumMaxSize),
        resolution: Number(sumResolution),
        include_tentative: sumIncludeTentative,
        build_hierarchy: sumBuildHierarchy,
        incremental: sumIncremental,
        verify_faithfulness: sumVerifyFaithfulness,
        concurrency: Number(sumConcurrency) > 0 ? Number(sumConcurrency) : undefined,
        use_llm: sumUseLlm,
      })
      await refreshAll()
      onMutated()
    } catch (e) {
      error = String(e.message || e)
    }
    sumBusy = false
  }

  async function resolveConflict(cid, winnerEdgeId, loserStatus) {
    resBusyId = cid
    error = ''
    try {
      await apiPost(`maintenance/contradictions/${encodeURIComponent(cid)}/resolve`, {
        ns,
        winner_edge_id: winnerEdgeId,
        loser_status: loserStatus,
        reason: winnerEdgeId ? 'Resolved via Epistia Studio' : 'Dismissed via Epistia Studio',
      })
      await refreshAll()
      onMutated()
    } catch (e) {
      error = String(e.message || e)
    }
    resBusyId = null
  }

  onMount(refreshAll)
</script>

<div class="ingest-page">
  <div class="ingest-status-bar">
    <div class="ingest-status-left">
      <strong style="color:var(--text-strong);font-size:14px">🛠 Graph Maintenance &amp; Hygiene</strong>
      <span class="muted-sep">·</span>
      <span class="badge mono">ns: {ns}</span>
      {#if !allowDebug}
        <span class="badge warn">read-only (dry-run available; pass --allow-debug to apply)</span>
      {/if}
    </div>
    <button class="ghost" onclick={refreshAll}>↻ Refresh health</button>
  </div>

  {#if error}
    <div class="error-bar" style="margin:0">
      <span>{error}</span>
      <button onclick={() => (error = '')}>✕</button>
    </div>
  {/if}

  {#if health}
    <div class="maint-stats">
      <div class="stat-tile"><div class="val">{health.content_nodes}</div><div class="lbl">Content Nodes</div></div>
      <div class="stat-tile"><div class="val" style="color:var(--ok)">{health.confirmed_edges}</div><div class="lbl">Confirmed Edges</div></div>
      <div class="stat-tile"><div class="val" style="color:var(--warn)">{health.tentative_edges ?? 0} / {health.proposed_edges}</div><div class="lbl">Tentative / Proposed ({health.unjudged_edges} unjudged)</div></div>
      <div class="stat-tile"><div class="val" style="color:var(--accent)">{health.variant_links}</div><div class="lbl">Variant / Alias Links</div></div>
      <div class="stat-tile"><div class="val" style="color:var(--violet)">{health.label_tags}</div><div class="lbl">Relation Tags ({health.untagged_relations} untagged)</div></div>
      <div class="stat-tile"><div class="val" style="color:{health.open_contradictions > 0 ? 'var(--bad)' : 'var(--ok)'}">{health.open_contradictions}</div><div class="lbl">Open Contradictions</div></div>
    </div>
  {/if}

  <div class="ingest-grid">
    <!-- Card 1: Link Variants -->
    <div class="ingest-card">
      <div class="panel-head"><span>1 · Judge-Gated Variant &amp; Alias Linker</span></div>
      <div class="ingest-body">
        <p class="note" style="margin:0">
          Discovers structural specialization pairs (e.g. <span class="mono">GPT-4o-mini —variant_of→ GPT-4o</span>) and verifies each candidate with the judge.
        </p>
        <div class="two-col">
          <label class="field">
            <span>Judge p threshold</span>
            <input type="number" bind:value={varThreshold} step="0.05" min="0.5" max="0.99" />
          </label>
          <label class="field">
            <span>Min cosine</span>
            <input type="number" bind:value={varCosine} step="0.05" min="0.3" max="0.99" />
          </label>
        </div>
        <div style="display:flex;gap:8px">
          <button style="flex:1" disabled={varBusy} onclick={() => runLinkVariants(true)}>
            {varBusy ? 'Scanning…' : 'Dry-Run Preview'}
          </button>
          <button class="primary" style="flex:1" disabled={varBusy || !allowDebug} onclick={() => runLinkVariants(false)}>
            {varBusy ? 'Running…' : 'Apply Links'}
          </button>
        </div>

        {#if varResult}
          <div class="job-metrics">
            <span class="badge">{varResult.nodes_scanned} scanned</span>
            <span class="badge">{varResult.candidates_judged} judged</span>
            <span class="badge confirmed">+{varResult.variant_links_created} variant_of</span>
            <span class="badge temporal">+{varResult.alias_links_created} alias_of</span>
            <span class="badge rejected">{varResult.rejected_by_judge} rejected</span>
          </div>
          {#if (varResult.links ?? []).length > 0}
            <div class="maint-list">
              {#each varResult.links as l, idx (idx)}
                <div class="card-item" style="margin-bottom:4px">
                  <strong>{l.child_label}</strong>
                  <span style="color:var(--accent);margin:0 5px">—{l.relation}→</span>
                  <strong>{l.parent_label}</strong>
                  <span class="badge mono" style="margin-left:6px">p {fmtP(l.probability)}</span>
                  {#if l.created}<span class="badge confirmed" style="margin-left:4px">created</span>{:else}<span class="badge proposed" style="margin-left:4px">preview</span>{/if}
                </div>
              {/each}
            </div>
          {:else}
            <div class="empty" style="padding:4px 0">No new variant/alias links above threshold.</div>
          {/if}
        {/if}
      </div>
    </div>

    <!-- Card 2: Cluster Relations -->
    <div class="ingest-card">
      <div class="panel-head"><span>2 · Bottom-Up Relation Clustering &amp; Tags</span></div>
      <div class="ingest-body">
        <p class="note" style="margin:0">
          Clusters untagged relation nodes by embedding similarity and induces or reuses canonical relation tags (<span class="mono">kind='label'</span>) for tag-aware SQL &amp; Ask queries.
        </p>
        <div class="two-col">
          <label class="field">
            <span>Cluster cosine</span>
            <input type="number" bind:value={clCosine} step="0.02" min="0.4" max="0.98" />
          </label>
          <label class="field">
            <span>Tag judge p</span>
            <input type="number" bind:value={clTagThresh} step="0.02" min="0.5" max="0.99" />
          </label>
        </div>
        <button class="primary" disabled={clBusy || !allowDebug} onclick={runClusterRelations}>
          {clBusy ? 'Clustering & inducing…' : 'Cluster Untagged Relations'}
        </button>

        {#if clResult}
          <div class="job-metrics">
            <span class="badge">{clResult.untagged_scanned} scanned</span>
            <span class="badge confirmed">+{clResult.tags_created} tags created</span>
            <span class="badge temporal">{clResult.tags_reused} tags reused</span>
            <span class="badge">{clResult.members_assigned} assigned</span>
          </div>
          {#if (clResult.clusters ?? []).length > 0}
            <div class="maint-list">
              {#each clResult.clusters as cl, idx (idx)}
                <div class="card-item" style="margin-bottom:4px">
                  <strong style="color:var(--violet)">{cl.tag_label}</strong>
                  <span class="badge mono" style="margin-left:6px">{cl.member_count} rels</span>
                  {#if cl.created}<span class="badge confirmed" style="margin-left:4px">new</span>{/if}
                </div>
              {/each}
            </div>
          {/if}
        {/if}
      </div>
    </div>

    <!-- Card 3: Entail Pending -->
    <div class="ingest-card">
      <div class="panel-head"><span>3 · Batch P1 Entailment &amp; P4 Contradictions</span></div>
      <div class="ingest-body">
        <p class="note" style="margin:0">
          Re-evaluates pending <span class="mono">proposed</span> edges with the judge using focused ≤8-question / ≤24 KB batches, optionally running P4 contradiction detection.
        </p>
        <div class="two-col">
          <label class="field">
            <span>Concurrency</span>
            <input type="number" bind:value={entailConc} min="1" max="6" />
          </label>
          <div style="display:flex;align-items:flex-end;padding-bottom:4px">
            <label class="tb-check">
              <input type="checkbox" bind:checked={entailContradictions} />
              Run P4 contradiction checks
            </label>
          </div>
        </div>
        <button class="primary" disabled={entailBusy || !allowDebug} onclick={runEntailPending}>
          {entailBusy ? 'Running P1 entailment…' : `Entail Pending (${health?.proposed_edges ?? 0} proposed)`}
        </button>

        {#if entailResult}
          <div class="job-metrics">
            <span class="badge">{entailResult.edges_checked} checked</span>
            <span class="badge confirmed">{entailResult.confirmed} confirmed</span>
            <span class="badge proposed">{entailResult.proposed_flagged} flagged</span>
            <span class="badge rejected">{entailResult.rejected} rejected</span>
            {#if entailResult.contradictions_recorded > 0}
              <span class="badge rejected">{entailResult.contradictions_recorded} contradictions</span>
            {/if}
          </div>
        {/if}
      </div>
    </div>

    <!-- Card 4: Community Summaries Overlay Layer -->
    <div class="ingest-card">
      <div class="panel-head"><span>4 · Community Summaries Layer (<span class="mono">summaries</span>)</span></div>
      <div class="ingest-body">
        <p class="note" style="margin:0">
          Runs pure-Rust Hierarchical Louvain over <span class="mono">base</span> (Level-0 sub-clusters + Level-1 macro themes), verifies summary sentences with Kev P1 Faithfulness Gate, and updates <span class="mono">summaries</span> incrementally by fingerprint.
        </p>
        <div class="two-col">
          <label class="field">
            <span>Min / Max cluster size</span>
            <div style="display:flex;gap:6px">
              <input type="number" bind:value={sumMinSize} min="2" max="25" style="flex:1" title="Min community size" />
              <input type="number" bind:value={sumMaxSize} min="0" max="200" style="flex:1" title="Soft max Level-0 size before recursive split (0 = disable)" />
            </div>
          </label>
          <label class="field">
            <span>Resolution γ / Concurrency</span>
            <div style="display:flex;gap:6px">
              <input type="number" bind:value={sumResolution} step="0.1" min="0.2" max="5.0" style="flex:1" title="Louvain resolution gamma" />
              <input type="number" bind:value={sumConcurrency} min="0" max="8" style="flex:1" title="Parallel waves (0 = auto: 1 local / 4 cloud)" />
            </div>
          </label>
        </div>
        <div style="display:flex;gap:12px;flex-wrap:wrap">
          <label class="tb-check" title="Reuse unchanged community summaries by SHA-256 fingerprint (0 LLM & 0 Kev)">
            <input type="checkbox" bind:checked={sumIncremental} />
            Incremental refresh
          </label>
          <label class="tb-check" title="Run C1-batched Kev P1 check on summary sentences and prune unsupported extrapolations">
            <input type="checkbox" bind:checked={sumVerifyFaithfulness} />
            Kev faithfulness gate (P1)
          </label>
          <label class="tb-check" title="Build Level-1 macro themes linking Level-0 sub-communities">
            <input type="checkbox" bind:checked={sumBuildHierarchy} />
            2-level hierarchy
          </label>
          <label class="tb-check">
            <input type="checkbox" bind:checked={sumUseLlm} />
            LLM synthesis
          </label>
          <label class="tb-check">
            <input type="checkbox" bind:checked={sumIncludeTentative} />
            Tentative edges
          </label>
        </div>
        <button class="primary" disabled={sumBusy || !allowDebug} onclick={runBuildSummaries}>
          {sumBusy ? 'Clustering, summarizing & verifying…' : '✦ Build / Refresh Summaries Layer'}
        </button>

        {#if sumResult}
          <div class="job-metrics">
            <span class="badge confirmed">+{sumResult.summaries_created} built ({sumResult.level1_created ?? 0} L1 · {sumResult.level0_created ?? 0} L0)</span>
            {#if (sumResult.summaries_reused ?? 0) > 0}
              <span class="badge temporal">{sumResult.summaries_reused} reused (0 LLM)</span>
            {/if}
            <span class="badge mono">Q={Number(sumResult.modularity ?? 0).toFixed(3)}</span>
            {#if sumResult.avg_faithfulness_p != null}
              <span class="badge confirmed">Kev faith {fmtP(sumResult.avg_faithfulness_p)}</span>
            {/if}
            {#if (sumResult.sentences_pruned ?? 0) > 0}
              <span class="badge proposed">{sumResult.sentences_pruned} pruned</span>
            {/if}
            {#if sumResult.concurrency_used}
              <span class="badge mono">{sumResult.concurrency_used}× conc</span>
            {/if}
            <span class="badge">{sumResult.links_created} links</span>
          </div>
          {#if (sumResult.summaries ?? []).length > 0}
            <div class="maint-list">
              {#each sumResult.summaries as s (s.node_id)}
                <div class="card-item" style="margin-bottom:4px">
                  <span class="badge {s.level >= 1 ? 'temporal' : 'mono'}" style="margin-right:5px">
                    {s.level >= 1 ? 'L1 Theme' : 'L0'}
                  </span>
                  <strong style="color:#10b981">{s.title}</strong>
                  <span class="badge mono" style="margin-left:6px">{s.member_count} nodes · {s.internal_edges} edges</span>
                  {#if s.faithfulness_p != null}
                    <span class="badge confirmed" style="margin-left:4px">faith {fmtP(s.faithfulness_p)}</span>
                  {/if}
                  {#if s.reused}
                    <span class="badge" style="margin-left:4px">reused</span>
                  {/if}
                  {#if s.sentences_pruned > 0}
                    <span class="badge proposed" style="margin-left:4px">-{s.sentences_pruned} sent</span>
                  {/if}
                  <div class="note" style="margin-top:3px">{s.summary}</div>
                </div>
              {/each}
            </div>
          {:else}
            <div class="empty" style="padding:4px 0">No communities with ≥ {sumMinSize} connected nodes detected yet.</div>
          {/if}
        {/if}
      </div>
    </div>

    <!-- Card 5: Open Contradictions -->
    <div class="ingest-card">
      <div class="panel-head"><span>5 · Open Contradictions ({contradictions.length})</span></div>
      <div class="ingest-body">
        {#if contradictions.length === 0}
          <div class="empty" style="padding:8px 0">No open contradictions in namespace <span class="mono">{ns}</span>.</div>
        {:else}
          <div class="maint-list" style="max-height:320px">
            {#each contradictions as c (c.id)}
              <div class="card-item">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
                  <span class="badge rejected">conflict p={fmtP(c.judge_p)}</span>
                  {#if c.decision_id}
                    <span class="mono link" onclick={() => onOpenDecision(c.decision_id)} role="button" tabindex="0" onkeydown={(e) => e.key === 'Enter' && onOpenDecision(c.decision_id)}>
                      decision ↗
                    </span>
                  {/if}
                </div>
                <div class="conflict-edge">
                  <strong>A:</strong> {c.edge_a.src_label} <span style="color:var(--accent)">—{c.edge_a.relation}→</span> {c.edge_a.dst_label}
                  <span class="badge mono">p {fmtP(c.edge_a.judge_p)}</span>
                </div>
                <div class="conflict-edge">
                  <strong>B:</strong> {c.edge_b.src_label} <span style="color:var(--violet)">—{c.edge_b.relation}→</span> {c.edge_b.dst_label}
                  <span class="badge mono">p {fmtP(c.edge_b.judge_p)}</span>
                </div>
                {#if allowDebug}
                  <div style="display:flex;gap:6px;margin-top:8px;flex-wrap:wrap">
                    <button class="primary" style="font-size:11px;padding:4px 8px" disabled={resBusyId === c.id} onclick={() => resolveConflict(c.id, c.edge_a.id, 'superseded')}>Keep A</button>
                    <button class="primary" style="font-size:11px;padding:4px 8px" disabled={resBusyId === c.id} onclick={() => resolveConflict(c.id, c.edge_b.id, 'superseded')}>Keep B</button>
                    <button style="font-size:11px;padding:4px 8px" disabled={resBusyId === c.id} onclick={() => resolveConflict(c.id, null, 'superseded')}>Dismiss</button>
                  </div>
                {/if}
              </div>
            {/each}
          </div>
        {/if}
      </div>
    </div>
  </div>

  {#if report}
    <div class="ingest-card">
      <div class="panel-head"><span>Latest Manage Report (read-only overlay)</span></div>
      <div class="ingest-body">
        <div class="maint-stats" style="grid-template-columns:repeat(4,1fr)">
          <div class="stat-tile"><div class="val">{report.clusters?.length ?? 0}</div><div class="lbl">Fork Clusters</div></div>
          <div class="stat-tile"><div class="val">{(report.coverage?.coverage_pct ?? 0).toFixed(1)}%</div><div class="lbl">Tag Coverage</div></div>
          <div class="stat-tile"><div class="val">{report.coverage?.unassigned_nodes ?? 0}</div><div class="lbl">Unassigned</div></div>
          <div class="stat-tile"><div class="val">{report.usage_total ?? 0}</div><div class="lbl">Total Usage</div></div>
        </div>
      </div>
    </div>
  {/if}
</div>
