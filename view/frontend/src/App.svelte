<script>
  import { onMount } from 'svelte'
  import { api, apiPost, apiDelete } from './lib/api.js'
  import GraphPanel, { KIND_COLORS, orbSvgDataUri } from './lib/GraphPanel.svelte'
  import IngestPanel from './lib/IngestPanel.svelte'
  import AskPanel from './lib/AskPanel.svelte'
  import MaintenancePanel from './lib/MaintenancePanel.svelte'
  import AppStatePanel from './lib/AppStatePanel.svelte'
  import SettingsPanel from './lib/SettingsPanel.svelte'

  let mode = $state('explore')
  let store = $state(null)
  let ns = $state('')
  let dbInfo = $state(null)
  let activeDb = $state('')
  let showNewDbModal = $state(false)
  let newDbName = $state('')
  let newDbNs = $state('default')
  let newDbInherit = $state(true)
  let newDbGoIngest = $state(true)
  let newDbBusy = $state(false)
  let profileBusy = $state(false)

  // Explore state
  let query = $state('')
  let searchMode = $state('hybrid')
  let kindFilter = $state('')
  let hits = $state([])
  let searched = $state(false)
  let busy = $state(false)

  // Graph view: 'overview' (whole graph) or 'focus' (bidirectional neighborhood)
  let viewMode = $state('overview')
  let overview = $state({ elements: { nodes: [], edges: [] }, node_count: 0, edge_count: 0, total_nodes: 0, hubs: [] })
  let focusId = $state(null)
  let selected = $state(null)
  let detail = $state(null)
  let hood = $state({ elements: { nodes: [], edges: [] }, node_count: 0, edge_count: 0 })

  let hist = $state([])
  let histIdx = $state(-1)

  let direction = $state('both') // 'both' | 'out' | 'in'
  let hops = $state(2)
  let tentative = $state(true)
  let proposed = $state(false)
  let superseded = $state(false)
  let asOf = $state('')
  let showEdgeLabels = $state(false)
  let edgeExplains = $state({}) // { [edgeId]: { busy, data, error } }
  let layout = $state('cose')
  let showLegend = $state(false)
  let showRelFilter = $state(false)
  let highlightKind = $state('')

  let relQuery = $state('')
  let relMatches = $state([])
  let viaSet = $state([])
  let tagFilter = $state('')
  let tagMembers = $state([])

  let tab = $state('node')
  let stats = $state(null)
  let rels = $state(null)
  let tags = $state([])
  let report = $state(null)

  // Overlay layers (Schema v7)
  let layers = $state([])
  let enabledLayers = $state([])
  let showAddLayer = $state(false)
  let newLayerName = $state('')
  let newLayerLabel = $state('')
  let newLayerColor = $state('#f59e0b')
  let newLayerReadonly = $state(false)
  let layerBusy = $state(false)

  const LAYER_PALETTE = ['#60a5fa', '#f59e0b', '#a855f7', '#10b981', '#ec4899', '#06b6d4']
  function layerColor(name) {
    const found = layers.find((l) => l.name === name)
    if (found?.color) return found.color
    if (name === 'base') return '#60a5fa'
    let h = 0
    for (let i = 0; i < (name || '').length; i++) h = (h * 31 + name.charCodeAt(i)) >>> 0
    return LAYER_PALETTE[1 + (h % (LAYER_PALETTE.length - 1))]
  }

  let layersFiltered = $derived(
    layers.length > 1 && enabledLayers.length > 0 && enabledLayers.length < layers.length
  )
  let layersParam = $derived(
    layers.length > 1 && enabledLayers.length > 0 && enabledLayers.length < layers.length
      ? enabledLayers.join(',')
      : undefined
  )

  function toggleLayer(name) {
    if (enabledLayers.includes(name)) {
      if (enabledLayers.length <= 1) return // keep at least 1 layer visible
      enabledLayers = enabledLayers.filter((x) => x !== name)
    } else {
      enabledLayers = [...enabledLayers, name]
    }
  }

  function selectAllLayers() {
    enabledLayers = layers.map((l) => l.name)
  }

  async function loadLayers(resetSelection = false) {
    if (!ns) return
    try {
      const res = await api('layers', { ns })
      const next = res?.layers ?? []
      layers = next
      if (resetSelection || enabledLayers.length === 0) {
        enabledLayers = next.map((l) => l.name)
      } else {
        const names = new Set(next.map((l) => l.name))
        const kept = enabledLayers.filter((n) => names.has(n))
        enabledLayers = kept.length > 0 ? kept : next.map((l) => l.name)
      }
    } catch (_) {
      layers = []
      enabledLayers = []
    }
  }

  async function createLayer(ev) {
    ev.preventDefault()
    const raw = newLayerName.trim().toLowerCase()
    if (!raw) return
    layerBusy = true; error = ''
    try {
      const res = await apiPost('layers', {
        ns,
        name: raw,
        label: newLayerLabel.trim() || raw,
        color: newLayerColor || '#f59e0b',
        readonly: newLayerReadonly,
        sort_order: layers.length * 10,
      })
      layers = res?.layers ?? layers
      if (!enabledLayers.includes(raw)) enabledLayers = [...enabledLayers, raw]
      newLayerName = ''; newLayerLabel = ''; newLayerReadonly = false; showAddLayer = false
    } catch (e) { fail(e) }
    layerBusy = false
  }

  async function removeLayer(name) {
    if (name === 'base') return
    if (!confirm(`Delete layer '${name}' and all nodes/edges owned by it? Nodes in other layers stay intact.`)) return
    layerBusy = true; error = ''
    try {
      const res = await apiDelete(`layers/${encodeURIComponent(name)}`, { ns })
      layers = res?.layers ?? layers.filter((l) => l.name !== name)
      enabledLayers = enabledLayers.filter((n) => n !== name)
      if (enabledLayers.length === 0) enabledLayers = layers.map((l) => l.name)
      await Promise.all([loadAux(), loadOverview()])
    } catch (e) { fail(e) }
    layerBusy = false
  }

  // Decisions (V2)
  let decs = $state([])
  let decFilter = $state('')
  let decSel = $state(null)
  let replayRes = $state(null)
  let replayBusy = $state(false)

  // Reason (V2)
  let rQuery = $state('')
  let rFunnel = $state(25)
  let rHops = $state(2)
  let rMargin = $state(0.2)
  let reasonRes = $state(null)
  let reasonBusy = $state(false)

  // Review (V3)
  let review = $state(null)
  let revSel = $state(null)
  let revBusy = $state(false)
  let revSort = $state('p_desc') // 'p_desc' | 'p_asc' | 'uncertain'
  let revMsg = $state('')

  let error = $state('')

  const KINDS = ['topic', 'claim', 'document', 'entity', 'concept', 'fact', 'event', 'relation']

  function fail(e) { error = String(e.message || e) }
  function fmtP(p) { return p == null ? '—' : Number(p).toFixed(3) }
  function fmtAge(days) {
    if (days == null || Number.isNaN(Number(days))) return ''
    const d = Number(days)
    if (d < 1 / 24) return `${Math.max(1, Math.round(d * 1440))}m`
    if (d < 1) return `${Math.round(d * 24)}h`
    if (d < 30) return `${Math.round(d)}d`
    return `${(d / 30).toFixed(1)}mo`
  }
  function usageTooltip(u) {
    if (!u) return ''
    const parts = []
    if (u.recall_hits != null) parts.push(`recall ${u.recall_hits}`)
    if (u.traversal_visits != null) parts.push(`walk ${u.traversal_visits}`)
    if (u.judge_inclusions != null) parts.push(`judge ${u.judge_inclusions}`)
    if (u.last_used_at) parts.push(`last ${u.last_used_at.slice(0, 16).replace('T', ' ')}`)
    return parts.join(' · ')
  }
  function shortUri(uri) {
    if (!uri) return ''
    const parts = uri.split('/')
    return parts[parts.length - 1] || uri
  }
  function fmtValidWindow(from, until) {
    if (!from && !until) return ''
    const f = from ? from.slice(0, 10) : '…'
    const u = until ? until.slice(0, 10) : 'present'
    return `${f} → ${u}`
  }
  function nodePropEntries(props) {
    if (!props || typeof props !== 'object' || Array.isArray(props)) return { scalars: [], complex: [] }
    const scalars = []
    const complex = []
    for (const [k, v] of Object.entries(props)) {
      if (v !== null && typeof v === 'object') {
        const summary = Array.isArray(v)
          ? `${v.length} item${v.length === 1 ? '' : 's'}`
          : `${Object.keys(v).length} key${Object.keys(v).length === 1 ? '' : 's'}`
        complex.push({ key: k, value: v, summary })
      } else {
        scalars.push({ key: k, value: v })
      }
    }
    return { scalars, complex }
  }

  async function loadStore(preferredNs = '') {
    try {
      const [st, dbs] = await Promise.all([api('store'), api('databases').catch(() => null)])
      store = st
      if (dbs) {
        dbInfo = dbs
        activeDb = dbs.active_db || ''
      }
      const urlNs = preferredNs || new URLSearchParams(window.location.search).get('ns')
      if (urlNs && (store.namespaces.includes(urlNs) || store.namespaces.length === 0)) {
        ns = urlNs
      } else if (store.namespaces.includes('default')) {
        ns = 'default'
      } else if (store.namespaces.length > 0) {
        ns = store.namespaces[0]
      } else {
        ns = store.default_namespace || 'default'
      }
      searchMode = store.embedder ? 'hybrid' : 'text'
      if (store.include_tentative != null) tentative = Boolean(store.include_tentative)
      await Promise.all([loadAux(), loadOverview(), loadTagsSilent()])
    } catch (e) { fail(e) }
  }

  function resetGraphUiState() {
    selected = null; focusId = null; detail = null; hits = []; searched = false
    viewMode = 'overview'; layout = 'cose'; highlightKind = ''; asOf = ''
    layers = []; enabledLayers = []; showAddLayer = false
    hood = { elements: { nodes: [], edges: [] }, node_count: 0, edge_count: 0 }
    decs = []; decSel = null; replayRes = null; reasonRes = null
    viaSet = []; relMatches = []; review = null; revSel = null; report = null
    hist = []; histIdx = -1
  }

  async function switchDb() {
    if (!activeDb) return
    error = ''
    try {
      const res = await apiPost('databases/switch', { name: activeDb })
      dbInfo = res
      activeDb = res.active_db || activeDb
      store = res.store
      resetGraphUiState()
      ns = store.namespaces.includes('default')
        ? 'default'
        : (store.namespaces[0] || store.default_namespace || 'default')
      searchMode = store.embedder ? 'hybrid' : 'text'
      if (store.include_tentative != null) tentative = Boolean(store.include_tentative)
      await Promise.all([loadAux(), loadOverview(), loadTagsSilent()])
      if (mode === 'decisions') loadDecisions()
      if (mode === 'review') loadReview()
    } catch (e) { fail(e) }
  }

  async function createNewDb(ev) {
    ev.preventDefault()
    if (!newDbName.trim()) return
    newDbBusy = true; error = ''
    try {
      const res = await apiPost('databases/create', {
        name: newDbName.trim(),
        namespace: newDbNs.trim() || 'default',
        inherit_providers: newDbInherit,
      })
      dbInfo = res
      activeDb = res.active_db || newDbName.trim()
      store = res.store
      resetGraphUiState()
      ns = res.namespace || newDbNs.trim() || 'default'
      searchMode = store.embedder ? 'hybrid' : 'text'
      showNewDbModal = false
      newDbName = ''
      await Promise.all([loadAux(), loadOverview(), loadTagsSilent()])
      if (newDbGoIngest) {
        mode = 'ingest'
      }
    } catch (e) { fail(e) }
    newDbBusy = false
  }

  async function switchProfile(ev) {
    const profile = ev.currentTarget.value
    if (!profile) return
    profileBusy = true; error = ''
    try {
      store = await apiPost('profile/switch', { profile })
    } catch (e) { fail(e) }
    profileBusy = false
  }

  async function loadAux() {
    if (!ns) return
    try {
      ;[stats, rels] = await Promise.all([api('stats', { ns }), api('relations', { ns })])
      await loadLayers(false)
    } catch (e) { fail(e) }
  }

  async function loadTagsSilent() {
    try { tags = await api('tags') } catch (_) { tags = [] }
  }

  async function loadOverview() {
    if (!ns) return
    try {
      overview = await api('graph/overview', {
        ns,
        limit: 160,
        proposed: proposed || undefined,
        tentative: tentative ? 'true' : 'false',
        superseded: superseded || undefined,
        as_of: asOf || undefined,
        layers: layersParam,
      })
    } catch (e) { fail(e) }
  }

  async function doSearch() {
    if (!query.trim()) {
      clearSearch()
      return
    }
    busy = true; error = ''
    try {
      const r = await api('search', { q: query, ns, mode: searchMode, kind: kindFilter, limit: 25, layers: layersParam })
      hits = r.hits
      searched = true
    } catch (e) { fail(e) }
    busy = false
  }

  function clearSearch() {
    query = ''
    hits = []
    searched = false
  }

  function pushHistory(id) {
    if (hist[histIdx] !== id) {
      hist = [...hist.slice(0, histIdx + 1), id]
      histIdx = hist.length - 1
    }
  }

  // Single-click: inspect node in right panel without reloading/reshuffling the current graph
  async function selectNode(id) {
    pushHistory(id)
    selected = id
    tab = 'node'
    error = ''
    try {
      detail = await api('node/' + encodeURIComponent(id), { ns })
    } catch (e) { fail(e) }
  }

  // Double-click or explicit "Focus": switch into bidirectional neighborhood around `id`
  async function focusNode(id) {
    pushHistory(id)
    selected = id
    focusId = id
    viewMode = 'focus'
    if (layout === 'cose') layout = 'concentric'
    tab = 'node'
    error = ''
    try {
      detail = await api('node/' + encodeURIComponent(id), { ns })
    } catch (e) { fail(e) }
  }

  function backToOverview() {
    viewMode = 'overview'
    focusId = null
    layout = 'cose'
    loadOverview()
  }

  function goBack() {
    if (histIdx > 0) {
      histIdx--
      const id = hist[histIdx]
      selected = id
      if (viewMode === 'focus') focusId = id
      api('node/' + encodeURIComponent(id), { ns }).then((d) => (detail = d)).catch(fail)
    }
  }

  function goForward() {
    if (histIdx < hist.length - 1) {
      histIdx++
      const id = hist[histIdx]
      selected = id
      if (viewMode === 'focus') focusId = id
      api('node/' + encodeURIComponent(id), { ns }).then((d) => (detail = d)).catch(fail)
    }
  }

  async function loadHood() {
    if (!focusId || !ns) return
    try {
      hood = await api(`node/${encodeURIComponent(focusId)}/neighborhood`, {
        ns,
        hops,
        direction,
        inverses: direction === 'out' ? true : undefined,
        proposed: proposed || undefined,
        tentative: tentative ? 'true' : 'false',
        superseded: superseded || undefined,
        via: viaSet.join(',') || undefined,
        as_of: asOf || undefined,
        layers: layersParam,
      })
    } catch (e) { fail(e) }
  }

  async function explainEdge(ev, edgeId) {
    ev.stopPropagation()
    edgeExplains = { ...edgeExplains, [edgeId]: { busy: true, data: null, error: '' } }
    try {
      const data = await apiPost('explain', { ns, edge_id: edgeId, motivate: true })
      edgeExplains = { ...edgeExplains, [edgeId]: { busy: false, data, error: '' } }
    } catch (e) {
      edgeExplains = { ...edgeExplains, [edgeId]: { busy: false, data: null, error: String(e.message || e) } }
    }
  }

  $effect(() => {
    const f = focusId, h = hops, d = direction, p = proposed, te = tentative, s = superseded, v = viaSet.join(','), t = asOf, lp = layersParam, n = ns, vm = viewMode
    if (vm === 'focus' && f && n && mode === 'explore') {
      loadHood()
    }
  })

  $effect(() => {
    const _p = proposed, _te = tentative, _s = superseded, _t = asOf, _lp = layersParam, n = ns, vm = viewMode
    if (vm === 'overview' && n && mode === 'explore') {
      loadOverview()
    }
  })

  let graphElements = $derived.by(() => {
    const base = viewMode === 'focus' ? hood.elements : overview.elements
    if (!tagFilter || !tagMembers.length) return base
    const relIds = new Set(tagMembers.map((m) => m.node_id))
    const edges = (base?.edges ?? []).filter((e) => relIds.has(e.data.rel_id))
    const nodeIds = new Set(edges.flatMap((e) => [e.data.source, e.data.target]))
    if (focusId) nodeIds.add(focusId)
    const nodes = (base?.nodes ?? []).filter((n) => nodeIds.has(n.data.id))
    return { nodes, edges }
  })

  function activeElements() {
    return graphElements
  }

  function visibleDetailEdges() {
    return (detail?.edges ?? []).filter((e) => superseded || e.status !== 'superseded')
  }
  function outgoingEdges() {
    return visibleDetailEdges().filter((e) => e.src === selected)
  }
  function incomingEdges() {
    return visibleDetailEdges().filter((e) => e.dst === selected && e.src !== selected)
  }

  async function searchRels() {
    if (!relQuery.trim()) { relMatches = []; return }
    try {
      relMatches = (await api('search', { q: relQuery, ns, mode: store?.embedder ? 'hybrid' : 'text', kind: 'relation', limit: 8 })).hits
    } catch (e) { fail(e) }
  }

  function toggleVia(id) {
    viaSet = viaSet.includes(id) ? viaSet.filter((x) => x !== id) : [...viaSet, id]
  }

  function relLabel(id) {
    return rels?.relations?.find((r) => r.id === id)?.label
      ?? relMatches.find((h) => h.id === id)?.label
      ?? id.slice(0, 8) + '…'
  }

  async function onTagFilter() {
    if (!tagFilter) { tagMembers = []; return }
    try { tagMembers = await api('tags/' + encodeURIComponent(tagFilter)) } catch (e) { fail(e) }
  }

  async function entailInView() {
    const els = activeElements()
    const ids = (els?.edges ?? []).filter((e) => e.data.status === 'proposed').map((e) => e.data.id)
    if (!ids.length) return
    error = ''
    try {
      await apiPost('debug/entail', { ns, edge_ids: ids })
      if (viewMode === 'focus') await loadHood()
      else await loadOverview()
      if (selected) detail = await api('node/' + encodeURIComponent(selected), { ns })
      await loadAux()
    } catch (e) { fail(e) }
  }

  async function doUnmerge(aliasId) {
    if (!confirm(`Unmerge alias ${relLabel(aliasId)}? Edges were never rewritten; resolution falls back immediately (D21).`)) return
    error = ''
    try { await apiPost('debug/unmerge', { ns, alias_id: aliasId }); await loadAux() } catch (e) { fail(e) }
  }

  function switchNs() {
    selected = null; focusId = null; detail = null; hits = []; searched = false
    viewMode = 'overview'; layout = 'cose'; highlightKind = ''; asOf = ''
    layers = []; enabledLayers = []; showAddLayer = false
    hood = { elements: { nodes: [], edges: [] }, node_count: 0, edge_count: 0 }
    decs = []; decSel = null; replayRes = null; reasonRes = null
    viaSet = []; relMatches = []; review = null; revSel = null
    hist = []; histIdx = -1
    loadAux()
    loadOverview()
    if (mode === 'decisions') loadDecisions()
    if (mode === 'review') loadReview()
  }

  // -- V2: decisions --
  async function loadDecisions() {
    try { decs = (await api('decisions', { ns, qtype: decFilter || undefined, limit: 50 })).decisions }
    catch (e) { fail(e) }
  }

  async function openDecision(id) {
    error = ''
    try {
      decSel = await api('decisions/' + encodeURIComponent(id))
      replayRes = null
      mode = 'decisions'
    } catch (e) { fail(e) }
  }

  async function doReplay() {
    if (!decSel) return
    replayBusy = true; error = ''
    try { replayRes = await apiPost('replay', { decision_id: decSel.id, margin: 0.2 }) }
    catch (e) { fail(e) }
    replayBusy = false
  }

  // -- V2: reason --
  async function doReason() {
    if (!rQuery.trim()) return
    const n = Number(rMargin)
    const cleanRMargin = Number.isFinite(n) && rMargin !== '' && rMargin != null
      ? Math.round(Math.min(0.5, Math.max(0, n)) * 10000) / 10000
      : 0.2
    rMargin = cleanRMargin
    reasonBusy = true; error = ''
    try {
      reasonRes = await apiPost('reason', { query: rQuery, ns, funnel: rFunnel, hops: rHops, margin: cleanRMargin })
    } catch (e) { fail(e) }
    reasonBusy = false
  }

  // -- V3: uncertain / optional review --
  let revBand = $state('tentative') // 'tentative' | 'low' | 'unjudged' | 'all'

  function sortedBandList() {
    const raw =
      revBand === 'tentative'
        ? (review?.tentative ?? [])
        : revBand === 'low'
          ? (review?.low ?? [])
          : revBand === 'unjudged'
            ? (review?.unjudged ?? [])
            : [...(review?.flagged ?? []), ...(review?.unjudged ?? [])]
    const list = [...raw]
    if (revSort === 'p_asc') {
      list.sort((a, b) => (a.judge_p ?? 0) - (b.judge_p ?? 0))
    } else if (revSort === 'uncertain') {
      list.sort((a, b) => (a.margin ?? 1) - (b.margin ?? 1))
    } else {
      list.sort((a, b) => (b.judge_p ?? -1) - (a.judge_p ?? -1))
    }
    return list
  }

  async function loadReview() {
    try { review = await api('review', { ns }) } catch (e) { fail(e) }
  }
  async function loadReport() {
    try { report = await api('manage/report') } catch (e) { fail(e) }
  }
  async function loadTags() {
    try { tags = await api('tags') } catch (e) { fail(e) }
  }

  function advanceReviewSelection(prevId) {
    const remaining = sortedBandList()
    if (!remaining.length) {
      revSel = null
      return
    }
    const stillThere = remaining.find((e) => e.id === prevId)
    revSel = stillThere ?? remaining[0]
  }

  async function revAct(status) {
    if (!revSel) return
    const curId = revSel.id
    revBusy = true; error = ''; revMsg = ''
    try {
      await apiPost(`debug/edge/${encodeURIComponent(curId)}/status`, { ns, status })
      await Promise.all([loadReview(), loadAux(), loadOverview()])
      revMsg = `Marked as ${status}.`
      advanceReviewSelection(status === 'proposed' ? curId : null)
    } catch (e) { fail(e) }
    revBusy = false
  }

  async function revEntail() {
    if (!revSel) return
    const curId = revSel.id
    revBusy = true; error = ''; revMsg = ''
    try {
      const res = await apiPost('debug/entail', { ns, edge_ids: [curId] })
      const r0 = res?.results?.[0]
      await Promise.all([loadReview(), loadAux(), loadOverview()])
      if (r0) {
        revMsg = `Re-judged (P1): ${r0.status} (p=${fmtP(r0.probability)}, ${r0.gate})`
      }
      advanceReviewSelection(curId)
    } catch (e) { fail(e) }
    revBusy = false
  }

  function setMode(m) {
    mode = m
    if (m === 'decisions' && decs.length === 0) loadDecisions()
    if (m === 'review') loadReview()
    if (m === 'report') loadReport()
    if (m === 'tags') loadTags()
  }

  function jumpToNode(id) {
    mode = 'explore'
    focusNode(id)
  }

  async function onIngestComplete(targetNs) {
    try {
      store = await api('store')
      if (targetNs && targetNs === ns) {
        await Promise.all([loadAux(), loadOverview()])
      }
    } catch (_) {}
  }

  async function openGraphNamespace(targetNs) {
    try {
      store = await api('store')
    } catch (_) {}
    if (targetNs && targetNs !== ns) {
      ns = targetNs
      switchNs()
    } else {
      await Promise.all([loadAux(), loadOverview()])
    }
    mode = 'explore'
  }

  onMount(loadStore)
</script>

{#snippet bars(probs, winner)}
  <div class="bars">
    {#each Object.entries(probs ?? {}).sort((a, b) => b[1] - a[1]) as [k, p] (k)}
      <div class="bar-row" class:win={k === winner}>
        <span class="bar-label mono">{k.length > 16 ? k.slice(0, 14) + '…' : k}</span>
        <span class="bar-track"><span class="bar-fill" style="width:{Math.max(1, p * 100)}%"></span></span>
        <span class="bar-p mono">{fmtP(p)}</span>
      </div>
    {/each}
  </div>
{/snippet}

{#snippet answerCard(id, a)}
  <div class="ans-card">
    <div class="ans-head">
      <strong class="mono">{id}</strong>
      <span class="badge">{a.type}</span>
      <span class="badge {a.gate === 'accepted' ? 'confirmed' : 'proposed'}">{a.gate}</span>
    </div>
    <div class="kv">
      <span class="k">value</span><span class="mono">{typeof a.value === 'boolean' ? (a.value ? 'true' : 'false') : a.value}</span>
      <span class="k">probability</span><span class="mono">{fmtP(a.probability)}</span>
      <span class="k">margin (D40)</span><span class="mono">{fmtP(a.margin)}</span>
      <span class="k">confidence</span><span class="mono">{fmtP(a.confidence)}</span>
    </div>
    {@render bars(a.probabilities, a.type === 'choice' ? a.value : (a.type === 'noul' ? (a.value ? 'true' : 'false') : null))}
  </div>
{/snippet}

<div class="app">
  <header>
    <div class="brand">
      <span class="brand-orb"></span>
      Epistia <span>Studio</span>
    </div>

    <div class="modes">
      <button class:active={mode === 'explore'} onclick={() => setMode('explore')}>Explore</button>
      <button class:active={mode === 'ingest'} onclick={() => setMode('ingest')}>✦ Ingest</button>
      <button class:active={mode === 'ask'} onclick={() => setMode('ask')}>✦ Ask</button>
      <button class:active={mode === 'review'} onclick={() => setMode('review')} title="Inspect tentative, low-confidence, and unjudged edges (optional curation)">
        Uncertain{#if stats?.action_needed} ({stats.action_needed}){/if}
      </button>
      <button class:active={mode === 'maintain'} onclick={() => setMode('maintain')}>Maintain</button>
      <button class:active={mode === 'app'} onclick={() => setMode('app')} title="Inspect Schema v9 app documents, threads, audit log, Undo/Redo, and soft-deleted nodes">App State</button>
      <button class:active={mode === 'decisions'} onclick={() => setMode('decisions')}>Decisions</button>
      <button class:active={mode === 'tags'} onclick={() => setMode('tags')}>Tags</button>
      <button class:active={mode === 'settings'} onclick={() => setMode('settings')} title="Configure Embedder, Judge, LLM servers, and profiles">Settings</button>
    </div>

    {#if dbInfo?.can_switch}
      <div class="db-picker">
        <select class="db-select" bind:value={activeDb} onchange={switchDb} title={`Active graph database (${dbInfo.db_dir})`}>
          {#each dbInfo.databases as d (d.name)}
            <option value={d.name}>🗄 {d.name}</option>
          {/each}
        </select>
        {#if dbInfo.can_create}
          <button class="new-db-btn" onclick={() => { showNewDbModal = true; error = '' }} title="Create a new empty Epistia graph database">
            + New Graph
          </button>
        {/if}
      </div>
    {/if}

    {#if store}
      <select class="ns-select" bind:value={ns} onchange={switchNs} title="Namespace">
        {#each (store.namespaces.length ? store.namespaces : [ns || 'default']) as n}
          <option value={n}>{n}</option>
        {/each}
      </select>
    {/if}

    <div class="grow"></div>

    <div class="status-pills">
      {#if (store?.available_profiles?.length ?? 0) > 1}
        <select
          class="profile-select"
          value={store.active_profile || store.available_profiles[0]}
          onchange={switchProfile}
          disabled={profileBusy}
          title={`Switch hybrid profile (fallback: ${store.fallback_profile ?? 'none'} · margin ${store.default_margin})`}
        >
          {#each store.available_profiles as p}
            <option value={p}>
              ⚡ {p}{p === store.active_profile && store.fallback_profile ? ` → ${store.fallback_profile}` : ''}
            </option>
          {/each}
        </select>
      {:else if store?.active_profile}
        <span
          class="badge profile"
          title={`Active profile: ${store.active_profile}${store.fallback_profile ? ` (fallback: ${store.fallback_profile})` : ''} · margin ${store.default_margin}`}
        >
          ⚡ {store.active_profile}{#if store.fallback_profile} → {store.fallback_profile}{/if}
        </span>
      {/if}
      {#if store?.embedder}
        <span class="badge ok" title="Embedder configured">embed: {store.embedder.model}</span>
        {#if !store.embedder_compatible}<span class="badge warn">⚠ meta mismatch</span>{/if}
      {:else if store}
        <span class="badge">text-only</span>
      {/if}
      {#if store?.judge}
        <span class="badge ok">judge: {store.judge.model}</span>
      {:else if store}
        <span class="badge">no judge</span>
      {/if}
      {#if store?.allow_debug}
        <span class="badge proposed" title="Debug actions enabled (VD3)">debug</span>
      {/if}
    </div>
  </header>

  {#if error}
    <div class="error-bar"><span>{error}</span><button onclick={() => (error = '')}>✕</button></div>
  {/if}

  {#if mode === 'explore'}
    <main>
      <!-- LEFT SIDEBAR: Search + Overview Hubs -->
      <aside>
        <div class="search-box">
          <form class="searchrow" onsubmit={(e) => { e.preventDefault(); doSearch() }}>
            <input bind:value={query} placeholder="Search graph… (Enter)" />
            {#if searched}
              <button type="button" class="ghost" onclick={clearSearch} title="Clear search">✕</button>
            {/if}
            <button class="primary" type="submit" disabled={busy}>{busy ? '…' : 'Go'}</button>
          </form>
          <div class="filter-row">
            <select bind:value={searchMode} title="Search mode">
              <option value="hybrid" disabled={!store?.embedder}>hybrid (RRF)</option>
              <option value="text">text (BM25)</option>
              <option value="semantic" disabled={!store?.embedder}>semantic</option>
            </select>
            <select bind:value={kindFilter} title="Filter by kind">
              <option value="">content kinds</option>
              {#each KINDS as k}<option value={k}>{k}</option>{/each}
            </select>
          </div>
        </div>

        <div class="panel-body">
          {#if searched}
            <div class="section-title">
              <span>Search hits ({hits.length})</span>
              <button class="ghost" style="font-size:11px;padding:1px 6px" onclick={clearSearch}>Overview</button>
            </div>
            {#if hits.length === 0}<div class="empty">No matching nodes.</div>{/if}
            {#each hits as h (h.id)}
              <div
                class="hit"
                class:selected={h.id === selected}
                onclick={() => selectNode(h.id)}
                ondblclick={() => focusNode(h.id)}
                role="button"
                tabindex="0"
                onkeydown={(e) => e.key === 'Enter' && selectNode(h.id)}
              >
                <div class="hub-row">
                  <img class="mini-orb" src={orbSvgDataUri(h.kind, 'normal')} alt="" />
                  <div class="label">{h.label}</div>
                </div>
                <div class="meta">
                  <span class="badge kind">{h.kind}</span>
                  <span class="badge {h.via}">{h.via}</span>
                  <span class="badge mono" title="RRF rank score (D38)">rrf {h.rrf.toFixed(4)}</span>
                </div>
              </div>
            {/each}
          {:else}
            {#if stats}
              <div class="stat-grid">
                <div class="stat-tile">
                  <div class="val">{overview.total_nodes ?? 0}</div>
                  <div class="lbl">Knowledge Nodes</div>
                </div>
                <div class="stat-tile">
                  <div class="val" style="color:var(--ok)">{stats.edges_by_status?.confirmed ?? 0}</div>
                  <div class="lbl">Confirmed Edges</div>
                </div>
                <div class="stat-tile">
                  <div class="val" style="color:var(--warn)">{(stats.edges_by_status?.tentative ?? 0) + (stats.edges_by_status?.proposed ?? 0)}</div>
                  <div class="lbl">Tentative / Proposed</div>
                </div>
                <div class="stat-tile">
                  <div class="val" style="color:var(--teal)">{stats.sources ?? 0}</div>
                  <div class="lbl">Sources</div>
                </div>
              </div>

              {#if layers.length > 0}
                <div class="section-title">
                  <span>◫ Layers ({layers.length})</span>
                  <div style="display:flex;gap:4px;align-items:center">
                    {#if layersFiltered}
                      <button class="ghost" style="font-size:10px;padding:1px 5px" onclick={selectAllLayers}>all</button>
                    {/if}
                    {#if store?.allow_debug}
                      <button class="ghost" style="font-size:11px;padding:0 5px" onclick={() => (showAddLayer = !showAddLayer)} title="Add overlay layer">
                        {showAddLayer ? '✕' : '+'}
                      </button>
                    {/if}
                  </div>
                </div>
                {#if showAddLayer}
                  <form class="layer-form" onsubmit={createLayer}>
                    <div class="layer-form-row">
                      <input bind:value={newLayerName} placeholder="layer slug (e.g. concepts)" required />
                      <input type="color" bind:value={newLayerColor} title="Layer color" class="layer-color-pick" />
                    </div>
                    <div class="layer-form-row">
                      <input bind:value={newLayerLabel} placeholder="Display label (optional)" />
                      <label class="tb-check" style="padding:0;font-size:10.5px" title="Prevent direct writes to this layer">
                        <input type="checkbox" bind:checked={newLayerReadonly} />
                        RO
                      </label>
                      <button type="submit" class="primary" style="padding:3px 8px;font-size:11px" disabled={layerBusy}>Add</button>
                    </div>
                  </form>
                {/if}
                <div class="layer-stack">
                  {#each layers as l (l.name)}
                    <div class="layer-row" class:off={!enabledLayers.includes(l.name)} title={l.description || (l.source_ref ? `Imported from ${l.source_ref}` : l.label)}>
                      <label class="layer-check">
                        <input
                          type="checkbox"
                          checked={enabledLayers.includes(l.name)}
                          disabled={layers.length === 1}
                          onchange={() => toggleLayer(l.name)}
                        />
                        <span class="dot" style="background:{layerColor(l.name)}"></span>
                        <span class="layer-name">{l.label}</span>
                        {#if l.readonly}<span class="layer-lock" title="Read-only layer">🔒</span>{/if}
                      </label>
                      <span class="layer-counts mono" title="{l.node_count} nodes · {l.edge_count} edges">
                        {l.node_count}n · {l.edge_count}e
                      </span>
                      {#if store?.allow_debug && l.name !== 'base'}
                        <button
                          type="button"
                          class="layer-del"
                          disabled={layerBusy}
                          onclick={() => removeLayer(l.name)}
                          title="Delete layer '{l.name}'"
                        >✕</button>
                      {/if}
                    </div>
                  {/each}
                </div>
              {/if}

              <div class="section-title">
                <span>Highlight kind</span>
                {#if highlightKind}
                  <button class="ghost" style="font-size:10px;padding:1px 5px" onclick={() => (highlightKind = '')}>clear</button>
                {/if}
              </div>
              <div class="kind-pills">
                {#each Object.entries(stats.nodes_by_kind ?? {}).filter(([k]) => k !== 'relation' && k !== 'label') as [k, cnt]}
                  <button
                    class="kind-pill"
                    class:active={highlightKind === k}
                    onclick={() => (highlightKind = highlightKind === k ? '' : k)}
                  >
                    <span class="dot" style="background:{KIND_COLORS[k] || '#94a3b8'}"></span>
                    <span>{k}</span>
                    <span class="cnt">{cnt}</span>
                  </button>
                {/each}
              </div>
            {/if}

            <div class="section-title">
              <span>Top Hubs</span>
              <span class="mono" style="font-size:10px;color:#64748b">dbl-click = focus</span>
            </div>
            {#each overview.hubs ?? [] as h (h.id)}
              <div
                class="hub-item"
                class:selected={h.id === selected}
                onclick={() => selectNode(h.id)}
                ondblclick={() => focusNode(h.id)}
                role="button"
                tabindex="0"
                onkeydown={(e) => e.key === 'Enter' && selectNode(h.id)}
              >
                <div class="hub-row">
                  <img class="mini-orb" src={orbSvgDataUri(h.kind, h.degree >= 5 ? 'hub' : 'normal')} alt="" />
                  <span class="hub-name">{h.label}</span>
                  <span class="hub-deg">{h.degree}</span>
                </div>
                <div class="hub-sub">
                  <span>{h.kind}</span>
                  <span
                    class="link"
                    onclick={(ev) => { ev.stopPropagation(); focusNode(h.id) }}
                    role="button"
                    tabindex="0"
                    onkeydown={(ev) => { if (ev.key === 'Enter') { ev.stopPropagation(); focusNode(h.id) } }}
                  >focus →</span>
                </div>
              </div>
            {/each}
            {#if (overview.hubs ?? []).length === 0}
              <div class="empty">
                No nodes in this namespace yet.
                {#if store?.allow_debug}
                  <div style="margin-top:10px">
                    <button class="primary" style="width:100%" onclick={() => (mode = 'ingest')}>
                      ✦ Ingest first document →
                    </button>
                  </div>
                {/if}
              </div>
            {/if}
          {/if}
        </div>
      </aside>

      <!-- CENTER: Full-bleed Graph Studio -->
      <section class="center">
        <div class="graph-topbar">
          <div class="toolbar-pill">
            <!-- Overview vs Focus switch -->
            <div class="seg">
              <button class:active={viewMode === 'overview'} onclick={backToOverview}>Overview</button>
              <button
                class:active={viewMode === 'focus'}
                disabled={!selected}
                onclick={() => selected && focusNode(selected)}
              >Focus</button>
            </div>

            {#if hist.length > 1}
              <div class="seg">
                <button onclick={goBack} disabled={histIdx <= 0} title="Back">←</button>
                <button onclick={goForward} disabled={histIdx >= hist.length - 1} title="Forward">→</button>
              </div>
            {/if}

            {#if viewMode === 'focus' && detail}
              <div class="focus-banner" title={detail.node.label}>
                <span class="dot" style="background:{KIND_COLORS[detail.node.kind] || '#60a5fa'}"></span>
                <span>{detail.node.label}</span>
              </div>

              <div class="seg" title="Edge traversal direction">
                <button class:active={direction === 'both'} onclick={() => (direction = 'both')}>↔ Both</button>
                <button class:active={direction === 'out'} onclick={() => (direction = 'out')}>→ Out</button>
                <button class:active={direction === 'in'} onclick={() => (direction = 'in')}>← In</button>
              </div>

              <select class="tb-select" bind:value={hops} title="Hop depth">
                {#each [1, 2, 3, 4] as h}<option value={h}>{h} {h === 1 ? 'hop' : 'hops'}</option>{/each}
              </select>
            {/if}

            <span class="tb-sep"></span>

            <label class="tb-check" title="Include tentative edges (p ≥ {store?.min_tentative_p ?? 0.50}) as dashed translucent links">
              <input type="checkbox" bind:checked={tentative} />
              Tentative (≥ {Number(store?.min_tentative_p ?? 0.50).toFixed(2)})
            </label>
            <label class="tb-check" title="Include all proposed edges regardless of score">
              <input type="checkbox" bind:checked={proposed} />
              All proposed
            </label>
            <label class="tb-check" title="Show superseded historical edges">
              <input type="checkbox" bind:checked={superseded} />
              History
            </label>
            <label class="tb-check">
              <input type="checkbox" bind:checked={showEdgeLabels} />
              Labels
            </label>

            <div class="time-pill" class:active={!!asOf} title="Bi-temporal snapshot: show edges valid on this date">
              <span class="time-icon">⏱</span>
              <input type="date" bind:value={asOf} aria-label="As of date" />
              {#if asOf}
                <button type="button" class="time-clear" onclick={() => (asOf = '')} title="Return to present">Now</button>
              {/if}
            </div>

            <select class="tb-select" bind:value={layout} title="Graph layout">
              <option value="cose">Force (constellation)</option>
              <option value="concentric">Concentric rings</option>
              <option value="breadthfirst">Hierarchy</option>
            </select>

            {#if viewMode === 'focus'}
              <button class="tb-btn" class:active={showRelFilter || viaSet.length > 0} onclick={() => (showRelFilter = !showRelFilter)}>
                Filter{viaSet.length ? ` (${viaSet.length})` : ''}
              </button>
            {/if}

            {#if tags.length > 0}
              <select class="tb-select" bind:value={tagFilter} onchange={onTagFilter} title="Filter by tag">
                <option value="">All tags</option>
                {#each tags as t (t.id)}<option value={t.id}>{t.label}</option>{/each}
              </select>
            {/if}

            <button class="tb-btn" class:active={showLegend} onclick={() => (showLegend = !showLegend)}>Legend</button>

            {#if store?.allow_debug && proposed}
              <button class="tb-btn" onclick={entailInView} title="Run P1 entailment on proposed edges in view">Entail visible</button>
            {/if}
          </div>

          {#if viewMode === 'focus' && (showRelFilter || viaSet.length > 0)}
            <div class="toolbar-pill">
              <form class="searchrow" style="flex:1;max-width:340px" onsubmit={(e) => { e.preventDefault(); searchRels() }}>
                <input bind:value={relQuery} placeholder="Filter by relation meaning (e.g. hosting, evaluates)…" />
                <button type="submit">Find</button>
              </form>
              <div class="chips" style="flex:1">
                {#each viaSet as id (id)}
                  <span class="chip on" onclick={() => toggleVia(id)} role="button" tabindex="0" onkeydown={(e) => e.key === 'Enter' && toggleVia(id)}>
                    {relLabel(id)} ✕
                  </span>
                {/each}
                {#each relMatches.filter((m) => !viaSet.includes(m.id)) as m (m.id)}
                  <span class="chip" onclick={() => toggleVia(m.id)} role="button" tabindex="0" onkeydown={(e) => e.key === 'Enter' && toggleVia(m.id)}>
                    + {m.label}
                  </span>
                {/each}
                {#if viaSet.length}
                  <button class="ghost" onclick={() => (viaSet = [])}>clear</button>
                {/if}
              </div>
            </div>
          {/if}
        </div>

        <div class="graphwrap">
          <GraphPanel
            elements={graphElements}
            selectedId={selected}
            {highlightKind}
            {showEdgeLabels}
            {layout}
            onSelect={selectNode}
            onFocus={focusNode}
            onEdgeTap={selectNode}
          />

          {#if showLegend}
            <div class="legend-card">
              <h4>Node orbs</h4>
              <div class="lrow"><img class="mini-orb" src={orbSvgDataUri('topic', 'normal')} alt="" />topic / entity</div>
              <div class="lrow"><img class="mini-orb" src={orbSvgDataUri('concept', 'normal')} alt="" />concept</div>
              <div class="lrow"><img class="mini-orb" src={orbSvgDataUri('document', 'normal')} alt="" />document</div>
              <div class="lrow"><img class="mini-orb" src={orbSvgDataUri('fact', 'normal')} alt="" />fact</div>
              <div class="lrow"><img class="mini-orb" src={orbSvgDataUri('event', 'normal')} alt="" />event</div>
              <div class="lrow"><img class="mini-orb" src={orbSvgDataUri('claim', 'normal')} alt="" />claim</div>
              <div class="lrow"><img class="mini-orb" src={orbSvgDataUri('relation', 'normal')} alt="" />relation</div>
              <div class="lrow"><img class="mini-orb" src={orbSvgDataUri('topic', 'selected')} alt="" />selected orb (size = connections)</div>
              <h4>Edges</h4>
              <div class="lrow"><span class="line out"></span>outgoing (on hover / select)</div>
              <div class="lrow"><span class="line inc"></span>incoming (on hover / select)</div>
              <div class="lrow"><span class="line variant"></span>variant_of / alias_of bridge</div>
              <div class="lrow"><span class="line dashed"></span>proposed (awaiting judge)</div>
              <div class="lrow"><span class="line dotted"></span>rejected</div>
              <div class="lrow muted">Hover any orb to spotlight links · Double-click to focus</div>
            </div>
          {/if}

          <div class="graphfoot">
            {#if viewMode === 'overview'}
              <strong>Overview</strong> · {activeElements().nodes?.length ?? 0} of {overview.total_nodes ?? 0} nodes · {activeElements().edges?.length ?? 0} edges · confirmed{tentative && !proposed ? ' + tentative' : ''}{proposed ? ' + all proposed' : ''}{superseded ? ' + history' : ''}{#if layersFiltered} · <span style="color:#f59e0b">◫ {enabledLayers.join(', ')}</span>{/if}{#if asOf} · <span style="color:#38bdf8">⏱ as of {asOf}</span>{/if}
            {:else}
              <strong>Focused</strong> · {activeElements().nodes?.length ?? 0} nodes · {activeElements().edges?.length ?? 0} edges · {direction === 'both' ? '↔ bidirectional' : direction === 'out' ? '→ outgoing' : '← incoming'} · {hops} {hops === 1 ? 'hop' : 'hops'}{#if layersFiltered} · <span style="color:#f59e0b">◫ {enabledLayers.join(', ')}</span>{/if}{#if asOf} · <span style="color:#38bdf8">⏱ as of {asOf}</span>{/if}
            {/if}
          </div>
        </div>
      </section>

      <!-- RIGHT INSPECTOR -->
      <aside class="right">
        <div class="tabs">
          <button class:active={tab === 'node'} onclick={() => (tab = 'node')}>Inspector</button>
          <button class:active={tab === 'stats'} onclick={() => (tab = 'stats')}>Stats</button>
          <button class:active={tab === 'vocab'} onclick={() => (tab = 'vocab')}>Relations</button>
        </div>

        <div class="panel-body">
          {#if tab === 'node'}
            {#if detail}
              <div class="detail-hero">
                <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
                  <span class="badge kind">
                    <img class="mini-orb sm" src={orbSvgDataUri(detail.node.kind, 'normal')} alt="" />
                    {detail.node.kind}
                  </span>
                  {#if detail.node.layer && detail.node.layer !== 'base'}
                    <span class="badge layer-badge" style="border-color:{layerColor(detail.node.layer)}">
                      <span class="dot" style="background:{layerColor(detail.node.layer)}"></span>
                      {detail.node.layer}
                    </span>
                  {/if}
                  {#if detail.node.slug}<span class="badge mono">{detail.node.slug}</span>{/if}
                  <span class="badge mono">conf {fmtP(detail.node.confidence)}</span>
                  {#if detail.usage}
                    <span class="badge mono" title={usageTooltip(detail.usage)}>used {detail.usage.use_count}×</span>
                    <span class="badge mono" title={`created ${detail.usage.created_at}`}>age {fmtAge(detail.usage.age_days)}</span>
                  {/if}
                </div>
                <h2>{detail.node.label}</h2>
                {#if detail.node.body}<div class="body">{detail.node.body}</div>{/if}
                <div class="mono" style="color:#64748b;font-size:10px">{detail.node.id}</div>
                <div class="detail-actions">
                  {#if viewMode === 'overview' || focusId !== selected}
                    <button class="primary" onclick={() => focusNode(selected)}>Focus neighborhood</button>
                  {:else}
                    <button onclick={backToOverview}>← Full overview</button>
                  {/if}
                </div>
              </div>

              {#if detail.node.props && typeof detail.node.props === 'object' && Object.keys(detail.node.props).length > 0}
                {@const propGroups = nodePropEntries(detail.node.props)}
                {#key detail.node.id}
                <details class="props-box" open={propGroups.scalars.length + propGroups.complex.length <= 10}>
                  <summary class="props-summary">
                    <span>Properties</span>
                    <span class="badge mono">{propGroups.scalars.length + propGroups.complex.length}</span>
                  </summary>
                  <div class="props-content">
                    {#if propGroups.scalars.length > 0}
                      <div class="prop-grid">
                        {#each propGroups.scalars as item (item.key)}
                          <div class="prop-key mono" title={item.key}>{item.key}</div>
                          <div class="prop-val">
                            {#if typeof item.value === 'boolean'}
                              <span class="prop-bool" class:is-true={item.value}>{item.value ? 'true' : 'false'}</span>
                            {:else if item.value === null}
                              <span class="prop-null">null</span>
                            {:else if typeof item.value === 'string' && /^https?:\/\//i.test(item.value)}
                              <a href={item.value} target="_blank" rel="noopener noreferrer">{item.value}</a>
                            {:else}
                              <span>{String(item.value)}</span>
                            {/if}
                          </div>
                        {/each}
                      </div>
                    {/if}
                    {#if propGroups.complex.length > 0}
                      <div class="prop-complex-list">
                        {#each propGroups.complex as item (item.key)}
                          <details class="prop-complex">
                            <summary>
                              <span class="mono">{item.key}</span>
                              <span class="prop-meta">{item.summary}</span>
                            </summary>
                            <pre class="prop-json">{JSON.stringify(item.value, null, 2)}</pre>
                          </details>
                        {/each}
                      </div>
                    {/if}
                  </div>
                </details>
                {/key}
              {/if}

              {#if outgoingEdges().length > 0}
                <div class="section-title">
                  <span style="color:#38bdf8">→ Outgoing ({outgoingEdges().length})</span>
                </div>
                {#each outgoingEdges() as e (e.id)}
                  <div
                    class="edge-card"
                    onclick={() => (viewMode === 'focus' ? focusNode(e.dst) : selectNode(e.dst))}
                    ondblclick={() => focusNode(e.dst)}
                    role="button"
                    tabindex="0"
                    onkeydown={(ev) => ev.key === 'Enter' && (viewMode === 'focus' ? focusNode(e.dst) : selectNode(e.dst))}
                  >
                    <div class="edge-head">
                      <span class="edge-dir out">→</span>
                      <span class="edge-rel">{e.relation}</span>
                      <span class="edge-target">{e.dst_label || e.dst.slice(0, 8) + '…'}</span>
                    </div>
                    {#if e.rel_body}<div class="relbody">{e.rel_body}</div>{/if}
                    {#if e.status === 'superseded' && e.evidence?.superseded?.reason}
                      <div class="relbody" style="color:#94a3b8;font-style:italic">Superseded: {e.evidence.superseded.reason}</div>
                    {/if}
                    <div style="display:flex;gap:5px;margin-top:5px;flex-wrap:wrap;align-items:center">
                      <span class="badge {e.status}">{e.certainty || e.status}</span>
                      {#if e.layer && e.layer !== 'base'}
                        <span class="badge layer-badge" style="border-color:{layerColor(e.layer)}">
                          <span class="dot" style="background:{layerColor(e.layer)}"></span>
                          {e.layer}
                        </span>
                      {/if}
                      <span class="badge mono">p {fmtP(e.judge_p)}</span>
                      {#if e.source_count > 1}
                        <span class="badge confirmed" title="Corroborated across {e.source_count} distinct sources">{e.source_count} sources</span>
                      {/if}
                      {#if e.valid_from || e.valid_until}
                        <span class="badge temporal" title={`Valid window: ${e.valid_from ?? 'unbounded'} → ${e.valid_until ?? 'present'}`}>
                          ⏱ {fmtValidWindow(e.valid_from, e.valid_until)}
                        </span>
                      {/if}
                      {#if e.use_count > 0}<span class="badge mono" title={usageTooltip(e)}>used {e.use_count}×</span>{/if}
                      {#if e.age_days != null}<span class="badge mono" title={`created ${e.created_at}`}>age {fmtAge(e.age_days)}</span>{/if}
                      {#if e.dst_kind}<span class="badge">{e.dst_kind}</span>{/if}
                      {#if e.judge_p != null}
                        <button
                          type="button"
                          class="tb-btn"
                          style="padding:1px 7px;font-size:10px;margin-left:auto"
                          disabled={edgeExplains[e.id]?.busy}
                          onclick={(ev) => explainEdge(ev, e.id)}
                          title="Motivate this probability score using Kev's evidence & LLM"
                        >
                          {edgeExplains[e.id]?.busy ? '…' : 'Why?'}
                        </button>
                      {/if}
                    </div>
                    {#if e.corroborations?.length > 0}
                      <div style="margin-top:6px;padding-top:5px;border-top:1px solid rgba(148,163,184,0.14);font-size:11px;color:#cbd5e1">
                        {#each e.corroborations as c (c.source_id)}
                          <div style="margin-bottom:3px">
                            <span class="mono" style="color:#94a3b8">{shortUri(c.source_uri)}{c.section ? ` · ${c.section}` : ''}</span>
                            {#if c.judge_p != null}<span class="badge mono" style="margin-left:4px">p {fmtP(c.judge_p)}</span>{/if}
                            {#if c.quote}<div style="color:#94a3b8;font-style:italic;margin-top:1px">“{c.quote}”</div>{/if}
                          </div>
                        {/each}
                      </div>
                    {/if}
                    {#if edgeExplains[e.id]?.data || edgeExplains[e.id]?.error}
                      <div style="margin-top:6px;padding:6px 8px;border-radius:6px;background:rgba(15,23,42,0.85);border:1px solid rgba(56,189,248,0.28);font-size:11px;color:#e2e8f0" onclick={(ev) => ev.stopPropagation()}>
                        {#if edgeExplains[e.id].error}
                          <div style="color:#fb7185">{edgeExplains[e.id].error}</div>
                        {:else}
                          {#each edgeExplains[e.id].data.uncertainty_reasons || [] as r}
                            <div style="color:#94a3b8;margin-bottom:3px">• {r}</div>
                          {/each}
                          {#if edgeExplains[e.id].data.motivation?.text}
                            <div style="margin-top:4px;color:#f8fafc;line-height:1.45">{edgeExplains[e.id].data.motivation.text}</div>
                            <div class="mono" style="margin-top:3px;font-size:10px;color:#64748b">motivated by {edgeExplains[e.id].data.motivation.model}</div>
                          {:else if edgeExplains[e.id].data.motivation_error}
                            <div style="color:#fbbf24;margin-top:3px">LLM motivation unavailable: {edgeExplains[e.id].data.motivation_error}</div>
                          {/if}
                        {/if}
                      </div>
                    {/if}
                  </div>
                {/each}
              {/if}

              {#if incomingEdges().length > 0}
                <div class="section-title">
                  <span style="color:#a78bfa">← Incoming ({incomingEdges().length})</span>
                </div>
                {#each incomingEdges() as e (e.id)}
                  <div
                    class="edge-card incoming"
                    onclick={() => (viewMode === 'focus' ? focusNode(e.src) : selectNode(e.src))}
                    ondblclick={() => focusNode(e.src)}
                    role="button"
                    tabindex="0"
                    onkeydown={(ev) => ev.key === 'Enter' && (viewMode === 'focus' ? focusNode(e.src) : selectNode(e.src))}
                  >
                    <div class="edge-head">
                      <span class="edge-dir inc">←</span>
                      <span class="edge-target">{e.src_label || e.src.slice(0, 8) + '…'}</span>
                      <span class="edge-rel">{e.relation}</span>
                    </div>
                    {#if e.rel_body}<div class="relbody">{e.rel_body}</div>{/if}
                    {#if e.status === 'superseded' && e.evidence?.superseded?.reason}
                      <div class="relbody" style="color:#94a3b8;font-style:italic">Superseded: {e.evidence.superseded.reason}</div>
                    {/if}
                    <div style="display:flex;gap:5px;margin-top:5px;flex-wrap:wrap;align-items:center">
                      <span class="badge {e.status}">{e.certainty || e.status}</span>
                      {#if e.layer && e.layer !== 'base'}
                        <span class="badge layer-badge" style="border-color:{layerColor(e.layer)}">
                          <span class="dot" style="background:{layerColor(e.layer)}"></span>
                          {e.layer}
                        </span>
                      {/if}
                      <span class="badge mono">p {fmtP(e.judge_p)}</span>
                      {#if e.source_count > 1}
                        <span class="badge confirmed" title="Corroborated across {e.source_count} distinct sources">{e.source_count} sources</span>
                      {/if}
                      {#if e.valid_from || e.valid_until}
                        <span class="badge temporal" title={`Valid window: ${e.valid_from ?? 'unbounded'} → ${e.valid_until ?? 'present'}`}>
                          ⏱ {fmtValidWindow(e.valid_from, e.valid_until)}
                        </span>
                      {/if}
                      {#if e.use_count > 0}<span class="badge mono" title={usageTooltip(e)}>used {e.use_count}×</span>{/if}
                      {#if e.age_days != null}<span class="badge mono" title={`created ${e.created_at}`}>age {fmtAge(e.age_days)}</span>{/if}
                      {#if e.src_kind}<span class="badge">{e.src_kind}</span>{/if}
                      {#if e.judge_p != null}
                        <button
                          type="button"
                          class="tb-btn"
                          style="padding:1px 7px;font-size:10px;margin-left:auto"
                          disabled={edgeExplains[e.id]?.busy}
                          onclick={(ev) => explainEdge(ev, e.id)}
                          title="Motivate this probability score using Kev's evidence & LLM"
                        >
                          {edgeExplains[e.id]?.busy ? '…' : 'Why?'}
                        </button>
                      {/if}
                    </div>
                    {#if e.corroborations?.length > 0}
                      <div style="margin-top:6px;padding-top:5px;border-top:1px solid rgba(148,163,184,0.14);font-size:11px;color:#cbd5e1">
                        {#each e.corroborations as c (c.source_id)}
                          <div style="margin-bottom:3px">
                            <span class="mono" style="color:#94a3b8">{shortUri(c.source_uri)}{c.section ? ` · ${c.section}` : ''}</span>
                            {#if c.judge_p != null}<span class="badge mono" style="margin-left:4px">p {fmtP(c.judge_p)}</span>{/if}
                            {#if c.quote}<div style="color:#94a3b8;font-style:italic;margin-top:1px">“{c.quote}”</div>{/if}
                          </div>
                        {/each}
                      </div>
                    {/if}
                    {#if edgeExplains[e.id]?.data || edgeExplains[e.id]?.error}
                      <div style="margin-top:6px;padding:6px 8px;border-radius:6px;background:rgba(15,23,42,0.85);border:1px solid rgba(56,189,248,0.28);font-size:11px;color:#e2e8f0" onclick={(ev) => ev.stopPropagation()}>
                        {#if edgeExplains[e.id].error}
                          <div style="color:#fb7185">{edgeExplains[e.id].error}</div>
                        {:else}
                          {#each edgeExplains[e.id].data.uncertainty_reasons || [] as r}
                            <div style="color:#94a3b8;margin-bottom:3px">• {r}</div>
                          {/each}
                          {#if edgeExplains[e.id].data.motivation?.text}
                            <div style="margin-top:4px;color:#f8fafc;line-height:1.45">{edgeExplains[e.id].data.motivation.text}</div>
                            <div class="mono" style="margin-top:3px;font-size:10px;color:#64748b">motivated by {edgeExplains[e.id].data.motivation.model}</div>
                          {:else if edgeExplains[e.id].data.motivation_error}
                            <div style="color:#fbbf24;margin-top:3px">LLM motivation unavailable: {edgeExplains[e.id].data.motivation_error}</div>
                          {/if}
                        {/if}
                      </div>
                    {/if}
                  </div>
                {/each}
              {/if}

              {#if detail.edges.length === 0}
                <div class="empty">No edges connected to this node.</div>
              {/if}

              {#if detail.mentions.length}
                <div class="section-title"><span>Provenance ({detail.mentions.length})</span></div>
                {#each detail.mentions as m}
                  <div class="card-item">
                    <div style="color:var(--teal);font-weight:600;font-size:12px">{shortUri(m.uri)}</div>
                    <div class="mono" style="color:var(--muted);margin-top:2px">chars {m.char_start ?? '?'}–{m.char_end ?? '?'}</div>
                  </div>
                {/each}
              {/if}

              {#if detail.decisions.length}
                <div class="section-title"><span>Decisions ({detail.decisions.length})</span></div>
                {#each detail.decisions as d (d.id)}
                  <div
                    class="card-item clickable"
                    onclick={() => openDecision(d.id)}
                    role="button"
                    tabindex="0"
                    onkeydown={(ev) => ev.key === 'Enter' && openDecision(d.id)}
                  >
                    <div style="display:flex;gap:6px;align-items:center">
                      <span class="badge">{d.qtype}</span>
                      <span class="mono" style="color:var(--text-strong)">{d.model}</span>
                      <span style="margin-left:auto;color:var(--accent)">↗</span>
                    </div>
                    <div class="mono" style="color:var(--muted);margin-top:3px">{d.created_at}</div>
                  </div>
                {/each}
              {/if}
            {:else}
              <div class="empty" style="padding:20px 6px;line-height:1.6">
                <strong style="color:var(--text-strong);font-style:normal;display:block;margin-bottom:6px">Graph Overview Active</strong>
                Click any node on the canvas or in <strong>Top Hubs</strong> to inspect its outgoing &amp; incoming connections.<br /><br />
                <strong>Double-click</strong> a node to focus its bidirectional neighborhood.
              </div>
            {/if}

          {:else if tab === 'stats'}
            {#if stats}
              <div class="section-title"><span>Nodes by kind</span></div>
              <div class="card-item">
                <div class="kv">
                  {#each Object.entries(stats.nodes_by_kind) as [k, v]}
                    <span class="k" style="display:flex;align-items:center;gap:6px">
                      <span class="dot" style="background:{KIND_COLORS[k] || '#94a3b8'}"></span>{k}
                    </span>
                    <span class="mono" style="text-align:right;color:var(--text-strong)">{v}</span>
                  {/each}
                </div>
              </div>
              <div class="section-title"><span>Edges by status</span></div>
              <div class="card-item">
                <div class="kv">
                  {#each Object.entries(stats.edges_by_status) as [k, v]}
                    <span class="k">{k}</span>
                    <span class="mono" style="text-align:right;color:var(--text-strong)">{v}</span>
                  {/each}
                </div>
              </div>
              <div class="section-title"><span>Store</span></div>
              <div class="card-item">
                <div class="kv">
                  <span class="k">relations</span><span class="mono" style="text-align:right">{stats.relations}</span>
                  <span class="k">aliases</span><span class="mono" style="text-align:right">{stats.aliases}</span>
                  <span class="k">inverse pairs</span><span class="mono" style="text-align:right">{stats.inverses}</span>
                  <span class="k">contradictions</span><span class="mono" style="text-align:right">{stats.contradictions}</span>
                  <span class="k">decisions logged</span><span class="mono" style="text-align:right">{stats.decisions}</span>
                  <span class="k">sources</span><span class="mono" style="text-align:right">{stats.sources}</span>
                </div>
              </div>
            {:else}<div class="empty">Loading…</div>{/if}

          {:else if tab === 'vocab'}
            {#if rels}
              <div class="section-title"><span>Relations ({rels.relations.length})</span></div>
              {#each rels.relations as r (r.id)}
                <div class="card-item clickable" onclick={() => selectNode(r.id)} role="button" tabindex="0" onkeydown={(e) => e.key === 'Enter' && selectNode(r.id)}>
                  <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
                    <strong style="color:var(--accent)">{r.label}</strong>
                    {#if r.alias_of}
                      <span class="badge warn">→ {r.alias_of.label}</span>
                      {#if store?.allow_debug}
                        <button class="ghost" onclick={(ev) => { ev.stopPropagation(); doUnmerge(r.id) }}>unmerge</button>
                      {/if}
                    {/if}
                  </div>
                  <div class="relbody">{r.body}</div>
                </div>
              {/each}
              {#if rels.inverses.length}
                <div class="section-title"><span>Inverse pairs</span></div>
                {#each rels.inverses as i}
                  <div class="card-item">{i.label_a} ↔ {i.label_b} <span class="badge mono">p {fmtP(i.judge_p)}</span></div>
                {/each}
              {/if}
            {:else}<div class="empty">Loading…</div>{/if}
          {/if}
        </div>
      </aside>
    </main>

  {:else if mode === 'ingest'}
    <main class="full-page ingest-main">
      <IngestPanel
        namespaces={store?.namespaces ?? []}
        activeNs={ns}
        {activeDb}
        allowDebug={Boolean(store?.allow_debug)}
        onComplete={onIngestComplete}
        onOpenGraph={openGraphNamespace}
      />
    </main>

  {:else if mode === 'ask'}
    <AskPanel
      {ns}
      hasJudge={Boolean(store?.judge)}
      allowDebug={Boolean(store?.allow_debug)}
      defaultMargin={store?.default_margin ?? 0.2}
      {layers}
      {enabledLayers}
      onToggleLayer={toggleLayer}
      onJumpNode={jumpToNode}
      onOpenDecision={openDecision}
    />

  {:else if mode === 'maintain'}
    <main class="full-page ingest-main">
      <MaintenancePanel
        {ns}
        allowDebug={Boolean(store?.allow_debug)}
        onMutated={async () => { await Promise.all([loadAux(), loadOverview(), loadTagsSilent()]) }}
        onOpenDecision={openDecision}
      />
    </main>

  {:else if mode === 'app'}
    <main class="full-page ingest-main">
      <AppStatePanel
        {ns}
        allowDebug={Boolean(store?.allow_debug)}
        onMutated={async () => { await Promise.all([loadAux(), loadOverview(), loadTagsSilent()]) }}
        onJumpNode={jumpToNode}
      />
    </main>

  {:else if mode === 'settings'}
    <main class="full-page ingest-main">
      <SettingsPanel
        allowDebug={Boolean(store?.allow_debug)}
        {activeDb}
        onReloaded={async () => { store = await api('store'); await Promise.all([loadAux(), loadOverview()]) }}
      />
    </main>

  {:else if mode === 'decisions'}
    <main>
      <aside>
        <div class="panel-head">
          <span>Decision log</span>
          <button class="ghost" onclick={loadDecisions}>↻</button>
        </div>
        <div class="panel-body">
          <div class="filter-row" style="margin-top:0;margin-bottom:10px">
            <select bind:value={decFilter} onchange={loadDecisions}>
              <option value="">all qtypes</option>
              {#each ['noul', 'choice', 'score', 'mixed'] as t}<option value={t}>{t}</option>{/each}
            </select>
          </div>
          {#each decs as d (d.id)}
            <div class="hit" class:selected={decSel?.id === d.id} onclick={() => openDecision(d.id)} role="button" tabindex="0"
                 onkeydown={(e) => e.key === 'Enter' && openDecision(d.id)}>
              <div style="display:flex;gap:6px;align-items:center">
                <span class="badge kind">{d.qtype}</span>
                <span class="mono" style="color:var(--text-strong)">{d.model}</span>
              </div>
              <div class="mono" style="color:var(--muted);margin-top:4px">{d.questions.length} question(s) · {d.created_at}</div>
            </div>
          {/each}
          {#if decs.length === 0}<div class="empty">No decisions logged yet.</div>{/if}
        </div>
      </aside>

      <section class="center">
        {#if decSel}
          <div class="controls-bar">
            <span class="mono" style="color:var(--text-strong)">{decSel.id}</span>
            <span class="badge kind">{decSel.qtype}</span>
            <span class="mono">sha256 {decSel.state_sha256.slice(0, 12)}…</span>
            <div style="flex:1"></div>
            <span class="mono">{decSel.created_at}</span>
          </div>
          <div class="insp-scroll">
            <div class="panel-head">State the judge saw</div>
            {#if decSel.state_view.kind === 'graph'}
              <div class="insp-graph">
                <GraphPanel elements={decSel.state_view.elements} layout="cose" showEdgeLabels={true} onSelect={jumpToNode} onFocus={jumpToNode} onEdgeTap={jumpToNode} />
              </div>
              {#if decSel.state_view.query}<div class="controls-bar mono">query: {decSel.state_view.query}</div>{/if}
            {:else}
              <pre class="pre">{decSel.state_view.text}</pre>
            {/if}
            <div class="panel-head">Answers — distributions, margin &amp; gate (D40)</div>
            <div class="ans-list">
              {#each Object.entries(decSel.answers) as [id, a] (id)}
                {@render answerCard(id, a)}
              {/each}
            </div>
          </div>
        {:else}
          <div class="empty" style="padding:36px">Select a decision from the log to inspect the exact state and probability distributions.</div>
        {/if}
      </section>

      <aside class="right">
        <div class="panel-head">Replay</div>
        <div class="panel-body">
          {#if decSel}
            <div class="card-item">
              <div class="kv">
                <span class="k">model</span><span class="mono">{decSel.model}</span>
                <span class="k">namespace</span><span>{decSel.namespace}</span>
                <span class="k">tokens in</span><span class="mono">{decSel.usage?.input_tokens ?? '—'}</span>
                <span class="k">tokens out</span><span class="mono">{decSel.usage?.output_tokens ?? '—'} (0)</span>
              </div>
            </div>
            <p class="note">Replay re-runs the archived state against the currently configured judge without mutating the graph (D8).</p>
            <button class="primary" style="width:100%" onclick={doReplay} disabled={replayBusy || !store?.judge}>
              {replayBusy ? 'Replaying…' : 'Replay with ' + (store?.judge?.model ?? 'judge')}
            </button>
            {#if replayRes}
              <div class="section-title"><span>Diff — old vs new</span></div>
              {#each replayRes.diff as d (d.question)}
                <div class="ans-card">
                  <div class="ans-head">
                    <strong class="mono">{d.question}</strong>
                    <span class="badge {d.changed ? 'proposed' : 'confirmed'}">{d.changed ? 'changed' : 'same'}</span>
                  </div>
                  <div class="kv">
                    <span class="k">old</span><span class="mono">{fmtP(d.old?.probability)} · {d.old?.gate ?? '—'}</span>
                    <span class="k">new</span><span class="mono">{fmtP(d.new?.probability)} · {d.new?.gate ?? '—'}</span>
                    <span class="k">Δp</span><span class="mono">{d.delta_p == null ? '—' : (d.delta_p >= 0 ? '+' : '') + d.delta_p.toFixed(4)}</span>
                  </div>
                </div>
              {/each}
            {/if}
          {:else}
            <div class="empty">Select a decision first.</div>
          {/if}
        </div>
      </aside>
    </main>

  {:else if mode === 'reason'}
    <main>
      <aside>
        <div class="panel-head">Reason inspector</div>
        <div class="panel-body">
          <form class="searchrow" onsubmit={(e) => { e.preventDefault(); doReason() }} novalidate>
            <input bind:value={rQuery} placeholder="Ask the graph…" />
            <button class="primary" type="submit" disabled={reasonBusy || !store?.judge}>{reasonBusy ? '…' : 'Run'}</button>
          </form>
          <div class="filter-row">
            <label class="mono" style="font-size:11px;color:var(--muted)">funnel <input type="number" bind:value={rFunnel} min="1" max="255" style="width:58px" /></label>
            <label class="mono" style="font-size:11px;color:var(--muted)">hops <input type="number" bind:value={rHops} min="1" max="5" style="width:48px" /></label>
            <label class="mono" style="font-size:11px;color:var(--muted)">margin <input type="number" bind:value={rMargin} step="0.01" min="0" max="0.5" style="width:58px" /></label>
          </div>
          {#if !store?.judge}<div class="empty">reason() requires a configured judge.</div>{/if}
          {#if reasonRes}
            <div class="section-title"><span>Funnel hits — p_relevant</span></div>
            {#each reasonRes.hits as h (h.id)}
              <div class="hit" onclick={() => jumpToNode(h.id)} role="button" tabindex="0"
                   onkeydown={(e) => e.key === 'Enter' && jumpToNode(h.id)}>
                <div class="label">{h.label}</div>
                <div class="meta">
                  <span class="badge {h.via}">{h.via}</span>
                  <span class="badge mono">p {fmtP(h.p_relevant)}</span>
                </div>
              </div>
            {/each}
          {/if}
        </div>
      </aside>

      <section class="center">
        <div class="controls-bar">
          <span>Subgraph sent to judge · <strong style="color:var(--ok)">green ring = winner</strong> · <strong style="color:var(--warn)">ghosts = pruned</strong></span>
          <div style="flex:1"></div>
          {#if reasonRes}<span class="mono">{reasonRes.provenance.node_count} in state · {reasonRes.pruned.length} pruned</span>{/if}
        </div>
        <div class="graphwrap">
          {#if reasonRes}
            <GraphPanel elements={reasonRes.elements} layout="cose" showEdgeLabels={true} onSelect={jumpToNode} onFocus={jumpToNode} onEdgeTap={jumpToNode} />
          {:else}
            <div class="empty" style="padding:36px">Run a question to visualize the funnel, expansion, pruning, and judge choice distribution.</div>
          {/if}
        </div>
      </section>

      <aside class="right">
        <div class="panel-head">Answer &amp; Provenance</div>
        <div class="panel-body">
          {#if reasonRes}
            {@render answerCard('answer', reasonRes.answer)}
            <div class="section-title"><span>Provenance</span></div>
            <div class="card-item">
              <div class="kv">
                <span class="k">decision</span>
                <span class="mono link" onclick={() => openDecision(reasonRes.provenance.decision_id)} role="button" tabindex="0"
                      onkeydown={(e) => e.key === 'Enter' && openDecision(reasonRes.provenance.decision_id)}>
                  {reasonRes.provenance.decision_id?.slice(0, 10)}… ↗
                </span>
                <span class="k">state sha</span><span class="mono">{reasonRes.provenance.state_sha256.slice(0, 12)}…</span>
                <span class="k">in state</span><span>{reasonRes.provenance.node_count} nodes · {reasonRes.provenance.edge_count} edges</span>
              </div>
            </div>
          {:else}
            <div class="empty">Run a query to inspect the answer and decision trail.</div>
          {/if}
        </div>
      </aside>
    </main>

  {:else if mode === 'review'}
    <main>
      <aside>
        <div class="panel-head">
          <span>Uncertain edges</span>
          <button class="ghost" onclick={loadReview}>↻</button>
        </div>
        <div class="panel-body">
          <p class="note">
            <strong>Tentative (≥ {Number(review?.min_tentative_p ?? store?.min_tentative_p ?? 0.50).toFixed(2)})</strong> edges already participate in traversal, PPR, and Ask with damped weight and promote automatically when corroborated. Manual review is optional.
          </p>
          <div style="display:flex;gap:4px;flex-wrap:wrap;margin-bottom:8px">
            <button type="button" class="tb-btn" class:active={revBand === 'tentative'} onclick={() => (revBand = 'tentative')}>
              Tentative ({review?.tentative?.length ?? 0})
            </button>
            <button type="button" class="tb-btn" class:active={revBand === 'low'} onclick={() => (revBand = 'low')}>
              Low ({review?.low?.length ?? 0})
            </button>
            <button type="button" class="tb-btn" class:active={revBand === 'unjudged'} onclick={() => (revBand = 'unjudged')}>
              Unjudged ({review?.unjudged?.length ?? 0})
            </button>
            <button type="button" class="tb-btn" class:active={revBand === 'all'} onclick={() => (revBand = 'all')}>
              All ({(review?.flagged?.length ?? 0) + (review?.unjudged?.length ?? 0)})
            </button>
          </div>
          <div class="filter-row" style="margin-top:0;margin-bottom:10px">
            <select bind:value={revSort} title="Sort uncertain edges">
              <option value="p_desc">Highest p first (near confirmed)</option>
              <option value="uncertain">Most uncertain (near 0.50)</option>
              <option value="p_asc">Lowest p first (near rejected)</option>
            </select>
          </div>
          <div class="section-title">
            <span>
              {#if revBand === 'tentative'}Tentative · active in graph ({sortedBandList().length})
              {:else if revBand === 'low'}Low · fallback only ({sortedBandList().length})
              {:else if revBand === 'unjudged'}Unjudged · needs P1 ({sortedBandList().length})
              {:else}All uncertain ({sortedBandList().length}){/if}
            </span>
          </div>
          {#each sortedBandList() as e (e.id)}
            <div class="hit" class:selected={revSel?.id === e.id} onclick={() => { revSel = e; revMsg = '' }} role="button" tabindex="0"
                 onkeydown={(ev) => { if (ev.key === 'Enter') { revSel = e; revMsg = '' } }}>
              <div class="label">{e.src_label} —{e.relation}→ {e.dst_label}</div>
              <div class="meta">
                <span class="badge proposed">{e.certainty || (e.judge_p == null ? 'unjudged' : 'tentative')}</span>
                {#if e.judge_p != null}
                  <span class="badge mono">p {fmtP(e.judge_p)}</span>
                  <span class="badge mono">margin {fmtP(e.margin)}</span>
                {/if}
                {#if e.source_count > 1}
                  <span class="badge confirmed">{e.source_count} sources</span>
                {/if}
              </div>
            </div>
          {/each}
          {#if sortedBandList().length === 0}
            <div class="empty">
              {#if revBand === 'unjudged'}No unjudged edges — everything has been scored by Kev.
              {:else}No edges in this certainty band.{/if}
            </div>
          {/if}
        </div>
      </aside>

      <section class="center">
        <div class="controls-bar">
          <span>Uncertain edge inspector</span>
          <div style="flex:1"></div>
          {#if revMsg}<span class="badge ok">{revMsg}</span>{/if}
          {#if revSel}<span class="mono">{revSel.id}</span>{/if}
        </div>
        <div class="insp-scroll">
          {#if revSel}
            <div class="ans-list">
              <div class="ans-card">
                <div class="ans-head">
                  <strong style="font-size:15px;color:var(--text-strong);display:flex;align-items:center;gap:6px;flex-wrap:wrap">
                    <img class="mini-orb" src={orbSvgDataUri(revSel.src_kind || 'topic', 'normal')} alt="" />
                    <span class="link" onclick={() => jumpToNode(revSel.src)} role="button" tabindex="0" onkeydown={(e) => e.key === 'Enter' && jumpToNode(revSel.src)}>{revSel.src_label}</span>
                    <span style="color:var(--accent);margin:0 4px">—{revSel.relation}→</span>
                    <img class="mini-orb" src={orbSvgDataUri(revSel.dst_kind || 'topic', 'normal')} alt="" />
                    <span class="link" onclick={() => jumpToNode(revSel.dst)} role="button" tabindex="0" onkeydown={(e) => e.key === 'Enter' && jumpToNode(revSel.dst)}>{revSel.dst_label}</span>
                  </strong>
                </div>
                <div class="relbody" style="margin:6px 0 10px;font-size:12.5px">{revSel.rel_body}</div>

                {#if revSel.corroborations?.length > 0}
                  <div class="section-title" style="margin-top:10px"><span>Corroborating sources ({revSel.corroborations.length})</span></div>
                  {#each revSel.corroborations as c (c.source_id)}
                    <div style="margin-bottom:6px">
                      <div class="rev-meta mono" style="font-size:11px;color:var(--teal)">
                        {shortUri(c.source_uri)}{c.section ? ` · § ${c.section}` : ''}
                        {#if c.judge_p != null}<span class="badge mono" style="margin-left:6px">p {fmtP(c.judge_p)}</span>{/if}
                      </div>
                      {#if c.quote}<blockquote class="rev-quote">“{c.quote}”</blockquote>{/if}
                      {#if c.note}<div class="rev-meta"><strong>Note:</strong> {c.note}</div>{/if}
                    </div>
                  {/each}
                {:else}
                  {#if revSel.evidence?.quote}
                    <div class="section-title" style="margin-top:10px"><span>Source quote</span></div>
                    <blockquote class="rev-quote">“{revSel.evidence.quote}”</blockquote>
                  {/if}
                  {#if revSel.evidence?.note}
                    <div class="rev-meta"><strong>Note:</strong> {revSel.evidence.note}</div>
                  {/if}
                  {#if revSel.evidence?.section}
                    <div class="rev-meta mono" style="font-size:11px;color:var(--teal)">§ {revSel.evidence.section}</div>
                  {/if}
                {/if}

                <div class="rev-nodes">
                  {#if revSel.src_body}
                    <div class="rev-node-box">
                      <div class="rev-node-lbl"><span class="badge kind">{revSel.src_kind || 'node'}</span> {revSel.src_label}</div>
                      <div class="relbody">{revSel.src_body}</div>
                    </div>
                  {/if}
                  {#if revSel.dst_body}
                    <div class="rev-node-box">
                      <div class="rev-node-lbl"><span class="badge kind">{revSel.dst_kind || 'node'}</span> {revSel.dst_label}</div>
                      <div class="relbody">{revSel.dst_body}</div>
                    </div>
                  {/if}
                </div>

                <div class="kv" style="margin-top:12px">
                  <span class="k">certainty</span><span class="badge proposed">{revSel.certainty || 'tentative'}</span>
                  <span class="k">judge_p</span><span class="mono">{fmtP(revSel.judge_p)}</span>
                  <span class="k">margin</span><span class="mono">{fmtP(revSel.margin)}</span>
                  <span class="k">sources</span><span class="mono">{revSel.source_count ?? 0}</span>
                  {#if revSel.valid_from || revSel.valid_until}
                    <span class="k">validity</span><span class="badge temporal">⏱ {fmtValidWindow(revSel.valid_from, revSel.valid_until)}</span>
                  {/if}
                </div>

                {#if revSel.judge_p != null}
                  <div style="margin-top:12px">
                    <button
                      type="button"
                      class="tb-btn"
                      disabled={edgeExplains[revSel.id]?.busy}
                      onclick={(ev) => explainEdge(ev, revSel.id)}
                    >
                      {edgeExplains[revSel.id]?.busy ? 'Motivating score…' : 'Why this score?'}
                    </button>
                    {#if edgeExplains[revSel.id]?.data || edgeExplains[revSel.id]?.error}
                      <div style="margin-top:8px;padding:8px 10px;border-radius:6px;background:rgba(15,23,42,0.85);border:1px solid rgba(56,189,248,0.28);font-size:12px;color:#e2e8f0">
                        {#if edgeExplains[revSel.id].error}
                          <div style="color:#fb7185">{edgeExplains[revSel.id].error}</div>
                        {:else}
                          {#each edgeExplains[revSel.id].data.uncertainty_reasons || [] as r}
                            <div style="color:#94a3b8;margin-bottom:3px">• {r}</div>
                          {/each}
                          {#if edgeExplains[revSel.id].data.motivation?.text}
                            <div style="margin-top:6px;color:#f8fafc;line-height:1.5">{edgeExplains[revSel.id].data.motivation.text}</div>
                            <div class="mono" style="margin-top:4px;font-size:10px;color:#64748b">motivated by {edgeExplains[revSel.id].data.motivation.model}</div>
                          {:else if edgeExplains[revSel.id].data.motivation_error}
                            <div style="color:#fbbf24;margin-top:4px">LLM motivation unavailable: {edgeExplains[revSel.id].data.motivation_error}</div>
                          {/if}
                        {/if}
                      </div>
                    {/if}
                  </div>
                {/if}

                <p class="note">Optional curation: confirming or rejecting records a <span class="mono">human_review</span> stamp that protects the status from automatic re-scoring. <strong>Re-judge (P1)</strong> re-runs Kev on this edge with focused source quotes.</p>
              </div>
            </div>
          {:else}
            <div class="empty" style="padding:36px">Select an edge from the list to inspect its score, quotes, and optional motivation.</div>
          {/if}
        </div>
      </section>

      <aside class="right">
        <div class="panel-head">Human Decision</div>
        <div class="panel-body">
          {#if revSel}
            {#if store?.allow_debug}
              <button class="primary" style="width:100%;margin-bottom:8px" disabled={revBusy} onclick={() => revAct('confirmed')}>✓ Confirm edge</button>
              <button class="danger" style="width:100%;margin-bottom:8px" disabled={revBusy} onclick={() => revAct('rejected')}>✕ Reject edge</button>
              <button style="width:100%;margin-bottom:8px" disabled={revBusy} onclick={() => revAct('proposed')}>Leave proposed</button>
              <button style="width:100%" disabled={revBusy} onclick={revEntail}>↻ Re-judge (P1)</button>
            {:else}
              <div class="empty">Read-only mode. Restart with <span class="mono">--allow-debug</span> to act on the queue.</div>
            {/if}
          {:else}
            <div class="empty">Select an edge first.</div>
          {/if}
        </div>
      </aside>
    </main>

  {:else if mode === 'report'}
    <main class="full-page">
      <div class="full-card">
        <div class="panel-head">
          <span>Manage Report (read-only · zero model calls)</span>
          <button class="ghost" onclick={loadReport}>↻ Refresh</button>
        </div>
        <div class="panel-body">
          {#if report && !report.error}
            <div class="stat-grid" style="grid-template-columns:repeat(4, 1fr)">
              <div class="stat-tile"><div class="val">{report.clusters?.length ?? 0}</div><div class="lbl">Fork Clusters</div></div>
              <div class="stat-tile"><div class="val">{(report.coverage?.coverage_pct ?? 0).toFixed(1)}%</div><div class="lbl">Tag Coverage</div></div>
              <div class="stat-tile"><div class="val">{report.coverage?.unassigned_nodes ?? 0}</div><div class="lbl">Unassigned</div></div>
              <div class="stat-tile"><div class="val">{report.usage_total ?? 0}</div><div class="lbl">Total Usage</div></div>
            </div>
            <div class="section-title"><span>Fork clusters (cosine ≥ {report.threshold})</span></div>
            {#each report.clusters ?? [] as c (c.id)}
              <div class="card-item" style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">
                <span class="badge mono">min_sim {c.min_sim?.toFixed(3)}</span>
                {#each c.members as m (m.id)}<span class="badge kind">{m.label}</span>{/each}
              </div>
            {/each}
            {#if (report.clusters?.length ?? 0) === 0}<div class="empty">No synonym clusters above threshold.</div>{/if}
            <div class="section-title"><span>Top usage</span></div>
            {#each report.usage_top ?? [] as u (u.id)}
              <div class="card-item clickable mono" onclick={() => jumpToNode(u.id)} role="button" tabindex="0" onkeydown={(e) => e.key === 'Enter' && jumpToNode(u.id)}>
                <strong style="color:var(--text-strong)">{u.label}</strong> · use={u.use_count} recall={u.recall_hits} traversal={u.traversal_visits} judge={u.judge_inclusions}
              </div>
            {/each}
          {:else}
            <div class="empty">{report?.error ?? 'Loading…'}<br />Run: <span class="mono">epistia-manage &lt;db&gt; --mode report</span></div>
          {/if}
        </div>
      </div>
    </main>

  {:else if mode === 'tags'}
    <main class="full-page">
      <div class="full-card">
        <div class="panel-head">
          <span>Tag Browser (definitions · versions · direction)</span>
          <button class="ghost" onclick={loadTags}>↻ Refresh</button>
        </div>
        <div class="panel-body">
          {#each tags as t (t.id)}
            <div class="card-item">
              <div style="display:flex;gap:8px;align-items:center;margin-bottom:4px">
                <strong style="color:var(--text-strong);font-size:13.5px">{t.label}</strong>
                {#if t.directional}<span class="badge proposed">directional</span>{:else}<span class="badge">categorical</span>{/if}
                <span class="badge mono">v{t.version} · p ≥ {t.threshold}</span>
              </div>
              <div class="relbody">{t.body}</div>
            </div>
          {/each}
          {#if tags.length === 0}
            <div class="empty">No tags yet — run <span class="mono">epistia-manage &lt;db&gt; --mode induce --label … --body …</span></div>
          {/if}
        </div>
      </div>
    </main>
  {/if}

  {#if showNewDbModal}
    <div class="modal-backdrop" onclick={() => (showNewDbModal = false)} role="presentation">
      <form class="modal-card" onclick={(e) => e.stopPropagation()} onsubmit={createNewDb}>
        <div class="panel-head">
          <span>Create New Epistia Graph</span>
          <button type="button" class="ghost" onclick={() => (showNewDbModal = false)}>✕</button>
        </div>
        <div class="ingest-body">
          <label class="field">
            <span>Graph name</span>
            <input
              bind:value={newDbName}
              placeholder="e.g. my-notes or research-2026"
              pattern="[A-Za-z0-9_-]+"
              required
              autofocus
            />
          </label>
          {#if dbInfo?.db_dir}
            <div class="mono" style="color:var(--muted);font-size:11px;margin-top:-4px">
              File: {dbInfo.db_dir}/<strong style="color:var(--accent)">{(newDbName.trim() || 'new-graph')}.db</strong>
            </div>
          {/if}
          <label class="field">
            <span>Initial namespace</span>
            <input bind:value={newDbNs} placeholder="default" />
          </label>
          <label class="tb-check">
            <input type="checkbox" bind:checked={newDbInherit} />
            Inherit active providers (embedder / judge / LLM)
          </label>
          <label class="tb-check">
            <input type="checkbox" bind:checked={newDbGoIngest} />
            Open ✦ Ingest Studio immediately after creation
          </label>
          <div style="display:flex;gap:8px;margin-top:6px">
            <button type="button" style="flex:1" onclick={() => (showNewDbModal = false)}>Cancel</button>
            <button type="submit" class="primary" style="flex:1.4" disabled={newDbBusy || !newDbName.trim()}>
              {newDbBusy ? 'Creating…' : 'Create & Switch'}
            </button>
          </div>
        </div>
      </form>
    </div>
  {/if}
</div>
