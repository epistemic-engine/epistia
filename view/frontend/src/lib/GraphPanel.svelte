<script module>
  export const KIND_COLORS = {
    topic: '#38bdf8',
    entity: '#60a5fa',
    concept: '#c084fc',
    document: '#2dd4bf',
    fact: '#4ade80',
    event: '#fbbf24',
    claim: '#fb7185',
    relation: '#94a3b8',
    label: '#f472b6',
  }

  const ORB_PALETTE = {
    topic:    { core: '#e0f2fe', mid: '#38bdf8', deep: '#1e3a8a', rim: '#7dd3fc', glow: '#38bdf8' },
    entity:   { core: '#dbeafe', mid: '#60a5fa', deep: '#1d4ed8', rim: '#93c5fd', glow: '#60a5fa' },
    concept:  { core: '#f3e8ff', mid: '#c084fc', deep: '#5b21b6', rim: '#d8b4fe', glow: '#a855f7' },
    document: { core: '#ccfbf1', mid: '#2dd4bf', deep: '#115e59', rim: '#5eead4', glow: '#14b8a6' },
    fact:     { core: '#dcfce7', mid: '#4ade80', deep: '#166534', rim: '#86efac', glow: '#22c55e' },
    event:    { core: '#fef3c7', mid: '#fbbf24', deep: '#92400e', rim: '#fde68a', glow: '#f59e0b' },
    claim:    { core: '#ffe4e6', mid: '#fb7185', deep: '#9f1239', rim: '#fda4af', glow: '#f43f5e' },
    relation: { core: '#f1f5f9', mid: '#94a3b8', deep: '#1e293b', rim: '#cbd5e1', glow: '#94a3b8' },
    label:    { core: '#fce7f3', mid: '#f472b6', deep: '#9d174d', rim: '#f9a8d4', glow: '#ec4899' },
  }

  const ORB_CACHE = new Map()

  function iconPathForKind(kind) {
    switch (kind) {
      case 'topic':
      case 'entity':
        // Geometric constellation / atom network glyph
        return `
          <g stroke="#ffffff" stroke-width="3.2" fill="none" stroke-linecap="round" stroke-linejoin="round" opacity="0.92">
            <line x1="64" y1="64" x2="46" y2="48"/>
            <line x1="64" y1="64" x2="84" y2="50"/>
            <line x1="64" y1="64" x2="52" y2="84"/>
            <line x1="64" y1="64" x2="82" y2="80"/>
            <circle cx="64" cy="64" r="6.5" fill="#ffffff"/>
            <circle cx="45" cy="47" r="4.2" fill="#ffffff"/>
            <circle cx="85" cy="49" r="4.2" fill="#ffffff"/>
            <circle cx="51" cy="85" r="3.8" fill="#ffffff"/>
            <circle cx="83" cy="81" r="3.8" fill="#ffffff"/>
          </g>`
      case 'document':
        // Crisp folded document glyph
        return `
          <g stroke="#ffffff" stroke-width="3.4" fill="none" stroke-linecap="round" stroke-linejoin="round" opacity="0.93">
            <path d="M47 39 h22 l12 12 v38 a4 4 0 0 1 -4 4 h-30 a4 4 0 0 1 -4 -4 v-46 a4 4 0 0 1 4 -4 z"/>
            <polyline points="69,39 69,51 81,51"/>
            <line x1="53" y1="62" x2="73" y2="62"/>
            <line x1="53" y1="72" x2="73" y2="72"/>
            <line x1="53" y1="82" x2="66" y2="82"/>
          </g>`
      case 'claim':
        // Rising insight / spark bar glyph
        return `
          <g stroke="#ffffff" stroke-width="3.5" fill="none" stroke-linecap="round" stroke-linejoin="round" opacity="0.94">
            <polyline points="42,78 55,63 66,70 84,48"/>
            <polyline points="73,48 84,48 84,59"/>
            <circle cx="42" cy="78" r="2.8" fill="#ffffff"/>
            <circle cx="55" cy="63" r="2.8" fill="#ffffff"/>
            <circle cx="66" cy="70" r="2.8" fill="#ffffff"/>
          </g>`
      case 'concept':
        // Luminous crystal / prism hexagon glyph
        return `
          <g stroke="#ffffff" stroke-width="3.3" fill="none" stroke-linecap="round" stroke-linejoin="round" opacity="0.93">
            <polygon points="64,37 86,50 86,78 64,91 42,78 42,50"/>
            <polyline points="42,50 64,64 86,50"/>
            <line x1="64" y1="64" x2="64" y2="91"/>
          </g>`
      case 'fact':
        // Verified diamond-check glyph
        return `
          <g stroke="#ffffff" stroke-width="3.8" fill="none" stroke-linecap="round" stroke-linejoin="round" opacity="0.94">
            <circle cx="64" cy="64" r="23" stroke-opacity="0.55"/>
            <polyline points="52,65 61,74 78,54"/>
          </g>`
      case 'event':
        // Temporal clock / pulse glyph
        return `
          <g stroke="#ffffff" stroke-width="3.5" fill="none" stroke-linecap="round" stroke-linejoin="round" opacity="0.94">
            <circle cx="64" cy="64" r="22"/>
            <polyline points="64,50 64,65 75,71"/>
          </g>`
      case 'relation':
        // Interlocking diamond / link glyph
        return `
          <g stroke="#ffffff" stroke-width="3.4" fill="none" stroke-linecap="round" stroke-linejoin="round" opacity="0.92">
            <polygon points="64,41 85,64 64,87 43,64"/>
            <circle cx="64" cy="64" r="5" fill="#ffffff"/>
          </g>`
      case 'label':
        // Tag glyph
        return `
          <g stroke="#ffffff" stroke-width="3.4" fill="none" stroke-linecap="round" stroke-linejoin="round" opacity="0.93">
            <path d="M44 46 h22 l20 20 l-18 18 l-20 -20 v-18 z"/>
            <circle cx="55" cy="57" r="3.4" fill="#ffffff"/>
          </g>`
      default:
        return `<circle cx="64" cy="64" r="14" fill="#ffffff" opacity="0.88"/>`
    }
  }

  export function orbSvgDataUri(kind, variant = 'normal') {
    const k = ORB_PALETTE[kind] ? kind : 'topic'
    const cacheKey = `${k}:${variant}`
    const cached = ORB_CACHE.get(cacheKey)
    if (cached) return cached

    const p = ORB_PALETTE[k]
    const isSelected = variant === 'selected'
    const isRoot = variant === 'root'
    const isWinner = variant === 'winner'
    const isHub = variant === 'hub'

    const rimStroke = isSelected
      ? '#fde047'
      : isWinner
        ? '#4ade80'
        : isRoot
          ? '#ffffff'
          : p.rim
    const rimWidth = isSelected ? 4.4 : (isRoot || isWinner ? 3.8 : isHub ? 3.2 : 2.6)
    const innerRing = isSelected
      ? `<circle cx="64" cy="64" r="52" fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="7 5" opacity="0.9"/>`
      : isHub || isRoot || isWinner
        ? `<circle cx="64" cy="64" r="52" fill="none" stroke="#ffffff" stroke-width="1.3" opacity="0.32"/>`
        : ''

    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128">
      <defs>
        <radialGradient id="body" cx="35%" cy="28%" r="72%" fx="32%" fy="24%">
          <stop offset="0%" stop-color="${p.core}" stop-opacity="0.96"/>
          <stop offset="32%" stop-color="${p.mid}" stop-opacity="0.92"/>
          <stop offset="76%" stop-color="${p.deep}" stop-opacity="0.96"/>
          <stop offset="100%" stop-color="#050814" stop-opacity="0.98"/>
        </radialGradient>
        <radialGradient id="caustic" cx="68%" cy="78%" r="48%">
          <stop offset="0%" stop-color="${p.rim}" stop-opacity="0.55"/>
          <stop offset="55%" stop-color="${p.mid}" stop-opacity="0.16"/>
          <stop offset="100%" stop-color="${p.deep}" stop-opacity="0"/>
        </radialGradient>
        <linearGradient id="spec" x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stop-color="#ffffff" stop-opacity="0.82"/>
          <stop offset="100%" stop-color="#ffffff" stop-opacity="0"/>
        </linearGradient>
        <linearGradient id="rimGrad" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#ffffff" stop-opacity="0.95"/>
          <stop offset="45%" stop-color="${rimStroke}" stop-opacity="0.92"/>
          <stop offset="100%" stop-color="${p.glow}" stop-opacity="0.65"/>
        </linearGradient>
      </defs>
      <!-- Glass orb sphere -->
      <circle cx="64" cy="64" r="59" fill="url(#body)"/>
      <!-- Internal caustic light bounce -->
      <circle cx="64" cy="64" r="57" fill="url(#caustic)"/>
      <!-- Top-left glass dome highlight -->
      <ellipse cx="48" cy="36" rx="26" ry="15" transform="rotate(-24 48 36)" fill="url(#spec)"/>
      <circle cx="34" cy="32" r="4.2" fill="#ffffff" opacity="0.72"/>
      <!-- Center kind glyph -->
      ${iconPathForKind(k)}
      <!-- Inner orbital ring for hubs/roots/selected -->
      ${innerRing}
      <!-- Luminous glass rim -->
      <circle cx="64" cy="64" r="58" fill="none" stroke="url(#rimGrad)" stroke-width="${rimWidth}"/>
    </svg>`

    const uri = 'data:image/svg+xml;utf8,' + encodeURIComponent(svg)
    ORB_CACHE.set(cacheKey, uri)
    return uri
  }
</script>

<script>
  import { onMount, untrack } from 'svelte'
  import cytoscape from 'cytoscape'

  let {
    elements,
    selectedId = null,
    highlightKind = '',
    showEdgeLabels = false,
    layout = 'cose',
    onSelect = () => {},
    onFocus = () => {},
    onEdgeTap = () => {},
  } = $props()

  let container = $state(null)
  let cy = null
  let hoverEdge = $state(null)
  let hoverNode = $state(null)

  function nodeSize(ele) {
    if (ele.data('root') || ele.data('winner')) return 52
    const deg = Number(ele.data('degree') || 0)
    return Math.min(62, Math.max(28, 26 + Math.sqrt(deg) * 8.5))
  }

  function orbForNode(ele) {
    const kind = ele.data('kind') || 'topic'
    if (ele.hasClass('selected-node')) return orbSvgDataUri(kind, 'selected')
    if (ele.data('winner')) return orbSvgDataUri(kind, 'winner')
    if (ele.data('root')) return orbSvgDataUri(kind, 'root')
    if (Number(ele.data('degree') || 0) >= 5) return orbSvgDataUri(kind, 'hub')
    return orbSvgDataUri(kind, 'normal')
  }

  function edgeGradientStops(ele) {
    const srcKind = ele.source()?.data('kind')
    const dstKind = ele.target()?.data('kind')
    const c1 = KIND_COLORS[srcKind] || '#38bdf8'
    const c2 = KIND_COLORS[dstKind] || '#a78bfa'
    return `${c1} ${c2}`
  }

  function fmtValidWindow(from, until) {
    if (!from && !until) return ''
    const f = from ? from.slice(0, 10) : '…'
    const u = until ? until.slice(0, 10) : 'present'
    return `${f} → ${u}`
  }

  function buildStyle(labelsOn) {
    return [
      {
        selector: 'node',
        style: {
          shape: 'ellipse',
          'background-opacity': 0,
          'background-image': orbForNode,
          'background-fit': 'cover',
          'background-clip': 'none',
          'border-width': 0,
          // Soft ambient neon outer halo
          'underlay-color': (ele) => KIND_COLORS[ele.data('kind')] || '#38bdf8',
          'underlay-shape': 'ellipse',
          'underlay-padding': (ele) => (Number(ele.data('degree') || 0) >= 5 ? 11 : 6),
          'underlay-opacity': (ele) => (Number(ele.data('degree') || 0) >= 5 ? 0.24 : 0.14),
          label: 'data(label)',
          color: '#e2e8f0',
          'font-family': 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
          'font-size': (ele) => (Number(ele.data('degree') || 0) >= 6 || ele.data('root') ? 12 : 10.5),
          'font-weight': (ele) => (Number(ele.data('degree') || 0) >= 6 || ele.data('root') ? 600 : 500),
          'text-valign': 'bottom',
          'text-margin-y': 7,
          'text-max-width': 132,
          'text-wrap': 'ellipsis',
          'text-outline-color': '#050812',
          'text-outline-width': 3,
          'text-outline-opacity': 0.92,
          width: nodeSize,
          height: nodeSize,
          'overlay-padding': 7,
          'overlay-opacity': 0,
          'transition-property': 'opacity, underlay-opacity, underlay-padding',
          'transition-duration': '0.18s',
        },
      },
      {
        selector: 'node[?root]',
        style: {
          'underlay-color': (ele) => KIND_COLORS[ele.data('kind')] || '#38bdf8',
          'underlay-padding': 16,
          'underlay-opacity': 0.36,
          'z-index': 25,
        },
      },
      {
        selector: 'node[?winner]',
        style: {
          'underlay-color': '#4ade80',
          'underlay-padding': 16,
          'underlay-opacity': 0.42,
          'z-index': 30,
        },
      },
      {
        selector: 'node[?pruned]',
        style: {
          opacity: 0.25,
          'underlay-opacity': 0.05,
        },
      },
      {
        selector: 'node[materialization_state = "deferred"]',
        style: {
          'border-width': 2.5,
          'border-style': 'dashed',
          'border-color': '#f59e0b',
          'border-opacity': 0.92,
          opacity: 0.85,
        },
      },
      {
        selector: 'node[materialization_state = "out_of_scope"]',
        style: {
          opacity: 0.36,
          'border-width': 1.5,
          'border-style': 'dotted',
          'border-color': '#64748b',
          'border-opacity': 0.8,
          'underlay-opacity': 0.05,
        },
      },
      {
        selector: 'node.sel-neighbor',
        style: {
          'underlay-padding': 13,
          'underlay-opacity': 0.34,
          'z-index': 40,
        },
      },
      {
        selector: 'node.selected-node',
        style: {
          width: (ele) => Math.max(58, nodeSize(ele) * 1.28),
          height: (ele) => Math.max(58, nodeSize(ele) * 1.28),
          'background-image': orbForNode,
          'underlay-color': '#fde047',
          'underlay-padding': 20,
          'underlay-opacity': 0.45,
          'underlay-shape': 'ellipse',
          'font-size': 13,
          'font-weight': 700,
          color: '#050812',
          'text-margin-y': 11,
          'text-max-width': 200,
          'text-background-color': '#fde047',
          'text-background-opacity': 0.96,
          'text-background-padding': '3px 9px',
          'text-background-shape': 'roundrectangle',
          'text-outline-width': 0,
          opacity: 1,
          'text-opacity': 1,
          'z-index': 999,
        },
      },
      {
        selector: 'edge',
        style: {
          width: (ele) => {
            const p = ele.data('judge_p')
            if (p == null) return 1.7
            return 1.35 + Math.max(0, Math.min(1, Number(p))) * 0.95
          },
          'line-fill': 'linear-gradient',
          'line-gradient-stop-colors': edgeGradientStops,
          'line-gradient-stop-positions': '0% 100%',
          'target-arrow-color': (ele) => KIND_COLORS[ele.target()?.data('kind')] || '#7dd3fc',
          'target-arrow-shape': 'triangle',
          'arrow-scale': 0.85,
          opacity: (ele) => {
            const p = ele.data('judge_p')
            if (p == null) return 0.46
            return 0.34 + Math.max(0, Math.min(1, Number(p))) * 0.32
          },
          'curve-style': 'bezier',
          'control-point-step-size': 40,
          label: labelsOn ? 'data(relation)' : '',
          'font-family': 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
          'font-size': 8.5,
          'font-weight': 500,
          color: '#e2e8f0',
          'text-background-color': '#091020',
          'text-background-opacity': labelsOn ? 0.86 : 0,
          'text-background-padding': '2px 6px',
          'text-background-shape': 'roundrectangle',
          'text-border-color': '#38bdf8',
          'text-border-width': labelsOn ? 0.7 : 0,
          'text-border-opacity': 0.35,
          'text-rotation': 'autorotate',
          'transition-property': 'opacity, width',
          'transition-duration': '0.16s',
        },
      },
      {
        selector: 'edge[relation="variant_of"], edge[relation="alias_of"]',
        style: {
          'line-fill': 'solid',
          'line-style': 'dashed',
          'line-dash-pattern': [7, 4],
          'line-color': '#22d3ee',
          'target-arrow-color': '#22d3ee',
          width: 2.1,
          opacity: 0.78,
        },
      },
      {
        selector: 'edge[certainty="tentative"]',
        style: {
          'line-fill': 'solid',
          'line-style': 'dashed',
          'line-dash-pattern': [6, 4],
          'line-color': '#f59e0b',
          'target-arrow-color': '#f59e0b',
          width: 1.5,
          opacity: 0.50,
        },
      },
      {
        selector: 'edge[status="proposed"][certainty!="tentative"], edge[status="tentative"][certainty!="tentative"]',
        style: {
          'line-fill': 'solid',
          'line-style': 'dotted',
          'line-color': '#fbbf24',
          'target-arrow-color': '#fbbf24',
          opacity: 0.42,
        },
      },
      {
        selector: 'edge[status="rejected"]',
        style: {
          'line-fill': 'solid',
          'line-style': 'dotted',
          'line-color': '#fb7185',
          'target-arrow-color': '#fb7185',
          opacity: 0.45,
        },
      },
      {
        selector: 'edge[status="superseded"]',
        style: {
          'line-fill': 'solid',
          'line-style': 'dashed',
          'line-dash-pattern': [3, 4],
          'line-color': '#64748b',
          'target-arrow-color': '#64748b',
          opacity: 0.38,
          width: 1.4,
        },
      },
      {
        selector: 'edge.sel-in',
        style: {
          'line-fill': 'solid',
          width: 2.9,
          opacity: 0.96,
          'line-color': '#c084fc',
          'target-arrow-color': '#c084fc',
          label: 'data(relation)',
          color: '#f8fafc',
          'font-size': 9.5,
          'font-weight': 600,
          'text-background-color': '#0b1224',
          'text-background-opacity': 0.94,
          'text-background-padding': '3px 7px',
          'text-background-shape': 'roundrectangle',
          'text-border-color': '#c084fc',
          'text-border-width': 1,
          'text-border-opacity': 0.65,
          'z-index': 35,
        },
      },
      {
        selector: 'edge.sel-out',
        style: {
          'line-fill': 'solid',
          width: 2.9,
          opacity: 0.96,
          'line-color': '#38bdf8',
          'target-arrow-color': '#38bdf8',
          label: 'data(relation)',
          color: '#f8fafc',
          'font-size': 9.5,
          'font-weight': 600,
          'text-background-color': '#0b1224',
          'text-background-opacity': 0.94,
          'text-background-padding': '3px 7px',
          'text-background-shape': 'roundrectangle',
          'text-border-color': '#38bdf8',
          'text-border-width': 1,
          'text-border-opacity': 0.65,
          'z-index': 35,
        },
      },
      {
        selector: 'edge.sel-in[relation="variant_of"], edge.sel-out[relation="variant_of"], edge.sel-in[relation="alias_of"], edge.sel-out[relation="alias_of"]',
        style: {
          'line-color': '#22d3ee',
          'target-arrow-color': '#22d3ee',
          'text-border-color': '#22d3ee',
        },
      },
      {
        selector: 'edge.sel-in[status="proposed"], edge.sel-out[status="proposed"], edge.sel-in[status="tentative"], edge.sel-out[status="tentative"]',
        style: {
          'line-color': '#fbbf24',
          'target-arrow-color': '#fbbf24',
          'text-border-color': '#fbbf24',
        },
      },
      {
        selector: 'edge.sel-in[status="superseded"], edge.sel-out[status="superseded"]',
        style: {
          'line-style': 'dashed',
          'line-color': '#94a3b8',
          'target-arrow-color': '#94a3b8',
          'text-border-color': '#94a3b8',
          opacity: 0.82,
        },
      },
      // Spotlight classes on hover
      {
        selector: '.dimmed',
        style: { opacity: 0.12, 'text-opacity': 0.16, 'underlay-opacity': 0.03 },
      },
      {
        selector: 'node.lit',
        style: {
          opacity: 1,
          'text-opacity': 1,
          'underlay-padding': 16,
          'underlay-opacity': 0.42,
          'z-index': 20,
        },
      },
      {
        selector: 'edge.lit',
        style: {
          'line-fill': 'solid',
          opacity: 0.98,
          width: 2.8,
          'line-color': '#38bdf8',
          'target-arrow-color': '#38bdf8',
          label: 'data(relation)',
          color: '#f8fafc',
          'font-size': 9.5,
          'font-weight': 600,
          'text-background-color': '#0b1224',
          'text-background-opacity': 0.95,
          'text-background-padding': '3px 7px',
          'text-background-shape': 'roundrectangle',
          'text-border-color': '#38bdf8',
          'text-border-width': 1,
          'text-border-opacity': 0.6,
          'z-index': 18,
        },
      },
      {
        selector: 'edge.lit-in',
        style: {
          'line-color': '#c084fc',
          'target-arrow-color': '#c084fc',
          'text-border-color': '#c084fc',
        },
      },
      {
        selector: 'edge.lit-out',
        style: {
          'line-color': '#38bdf8',
          'target-arrow-color': '#38bdf8',
          'text-border-color': '#38bdf8',
        },
      },
      {
        selector: 'edge.lit[status="proposed"], edge.lit[status="tentative"]',
        style: {
          'line-color': '#fbbf24',
          'target-arrow-color': '#fbbf24',
          'text-border-color': '#fbbf24',
        },
      },
    ]
  }

  /**
   * Deterministic post-layout overlap relaxation for Force (`cose`): guarantees
   * every pair of orbs maintains at least `r_a + r_b + minGap` separation (with
   * gentle extra breathing room for horizontal labels) without destroying cluster structure.
   */
  function enforceMinNodeSpacing(minGap = 56) {
    if (!cy) return
    const nodes = cy.nodes()
    const count = nodes.length
    if (count < 2) return

    const pts = []
    for (let i = 0; i < count; i++) {
      const n = nodes[i]
      const pos = n.position()
      pts.push({
        node: n,
        x: pos.x,
        y: pos.y,
        r: nodeSize(n) * 0.5,
      })
    }

    const maxPasses = 20
    for (let pass = 0; pass < maxPasses; pass++) {
      let moved = false
      for (let i = 0; i < count; i++) {
        const a = pts[i]
        for (let j = i + 1; j < count; j++) {
          const b = pts[j]
          let dx = b.x - a.x
          let dy = b.y - a.y
          // Slight horizontal label clearance when two orbs sit near the same row
          const sameRowBoost = Math.abs(dy) < 42 ? 18 : 0
          const minDist = a.r + b.r + minGap + sameRowBoost
          const distSq = dx * dx + dy * dy
          if (distSq >= minDist * minDist) continue

          let dist = Math.sqrt(distSq)
          if (dist < 0.01) {
            const angle = ((i * 73 + j * 137) % 360) * (Math.PI / 180)
            dx = Math.cos(angle)
            dy = Math.sin(angle)
            dist = 1
          }
          const push = (minDist - dist) * 0.52
          const nx = (dx / dist) * push
          const ny = (dy / dist) * push
          a.x -= nx
          a.y -= ny
          b.x += nx
          b.y += ny
          moved = true
        }
      }
      if (!moved) break
    }

    cy.batch(() => {
      for (let i = 0; i < count; i++) {
        pts[i].node.position({ x: pts[i].x, y: pts[i].y })
      }
    })
  }

  function runLayout(animate = true) {
    if (!cy || cy.nodes().length === 0) return
    const nCount = cy.nodes().length
    let opts
    if (layout === 'concentric') {
      opts = {
        name: 'concentric',
        concentric: (n) => (n.data('root') ? 1000 : 500 - Number(n.data('depth') || 0) * 100 + Number(n.data('degree') || 0)),
        levelWidth: () => 2,
        animate: animate && nCount < 140,
        animationDuration: 340,
        padding: 64,
        minNodeSpacing: 56,
      }
    } else if (layout === 'breadthfirst') {
      opts = {
        name: 'breadthfirst',
        directed: false,
        spacingFactor: 1.55,
        animate: animate && nCount < 140,
        animationDuration: 340,
        padding: 64,
      }
    } else {
      opts = {
        name: 'cose',
        animate: animate && nCount < 120,
        animationDuration: 420,
        fit: false,
        padding: 72,
        nodeRepulsion: () => (nCount > 80 ? 110000 : nCount > 35 ? 65000 : 32000),
        idealEdgeLength: () => (nCount > 80 ? 195 : nCount > 35 ? 165 : 135),
        edgeElasticity: () => 140,
        nodeOverlap: 56,
        componentSpacing: 120,
        gravity: 0.14,
        numIter: 950,
        stop: () => {
          enforceMinNodeSpacing(56)
          if (cy) cy.fit(undefined, 64)
        },
      }
    }
    cy.layout(opts).run()
  }

  function applySpotlight(node) {
    if (!cy) return
    cy.elements().removeClass('dimmed lit lit-in lit-out')
    if (!node) {
      applyKindHighlight()
      return
    }
    const hood = node.closedNeighborhood()
    cy.elements().not(hood).addClass('dimmed')
    hood.addClass('lit')
    node.incomers('edge').addClass('lit-in')
    node.outgoers('edge').addClass('lit-out')
  }

  function applyKindHighlight() {
    if (!cy) return
    cy.elements().removeClass('dimmed lit lit-in lit-out')
    if (!highlightKind) return
    const matching = cy.nodes(`[kind="${highlightKind}"]`)
    if (matching.length === 0) return
    cy.elements().addClass('dimmed')
    matching.removeClass('dimmed').addClass('lit')
    matching.connectedEdges().removeClass('dimmed').addClass('lit')
  }

  function centerOnNode(target, animate = true) {
    if (!cy || !target || !target.length) return
    hoverNode = null
    hoverEdge = null
    cy.elements().removeClass('dimmed lit lit-in lit-out')
    const pos = target.position()
    const zoom = cy.zoom()
    const pan = {
      x: cy.width() / 2 - pos.x * zoom,
      y: cy.height() / 2 + 16 - pos.y * zoom,
    }
    cy.stop(true)
    if (animate) {
      cy.animate({ pan, duration: 260, easing: 'ease-out-cubic' })
    } else {
      cy.pan(pan)
    }
  }

  function applySelectionVisuals(center = false) {
    if (!cy) return
    cy.elements().removeClass('selected-node sel-neighbor sel-in sel-out')
    if (!selectedId) return
    const target = cy.getElementById(selectedId)
    if (!target || !target.length) return

    target.addClass('selected-node')
    target.neighborhood('node').addClass('sel-neighbor')
    target.incomers('edge').addClass('sel-in')
    target.outgoers('edge').addClass('sel-out')

    if (center) {
      centerOnNode(target, true)
    }
  }

  function centerSelected() {
    if (!cy || !selectedId) return
    centerOnNode(cy.getElementById(selectedId), true)
  }

  function zoomIn() {
    if (!cy) return
    cy.animate({ zoom: { level: Math.min(5.0, cy.zoom() * 1.4), renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } }, duration: 140 })
  }
  function zoomOut() {
    if (!cy) return
    cy.animate({ zoom: { level: Math.max(0.1, cy.zoom() / 1.4), renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } }, duration: 140 })
  }
  function fitGraph() {
    if (!cy) return
    cy.animate({ fit: { padding: 56 }, duration: 220 })
  }

  onMount(() => {
    cy = cytoscape({
      container,
      elements: [],
      style: buildStyle(showEdgeLabels),
      wheelSensitivity: 1.2,
      minZoom: 0.1,
      maxZoom: 5.0,
    })

    let lastTapId = null
    let lastTapAt = 0

    cy.on('tap', 'node', (evt) => {
      const id = evt.target.id()
      const now = Date.now()
      if (lastTapId === id && now - lastTapAt < 340) {
        lastTapId = null
        onFocus(id)
      } else {
        lastTapId = id
        lastTapAt = now
        onSelect(id)
      }
    })

    cy.on('mouseover', 'node', (evt) => {
      const n = evt.target
      applySpotlight(n)
      const p = evt.renderedPosition
      const inN = n.incomers('edge').length
      const outN = n.outgoers('edge').length
      hoverNode = {
        x: p.x,
        y: p.y,
        label: n.data('label'),
        kind: n.data('kind'),
        layer: n.data('layer') || 'base',
        inN,
        outN,
      }
    })

    cy.on('mouseout', 'node', () => {
      hoverNode = null
      applySpotlight(null)
    })

    cy.on('mouseover', 'edge', (evt) => {
      const e = evt.target
      const d = e.data()
      cy.elements().removeClass('dimmed lit lit-in lit-out')
      e.addClass('lit')
      e.connectedNodes().addClass('lit')
      const p = evt.renderedPosition
      hoverEdge = {
        x: p.x,
        y: p.y,
        src: e.source().data('label'),
        dst: e.target().data('label'),
        relation: d.relation,
        rel_body: d.rel_body,
        layer: d.layer || 'base',
        status: d.status,
        certainty: d.certainty,
        judge_p: d.judge_p,
        source_count: d.source_count || 0,
        valid_from: d.valid_from,
        valid_until: d.valid_until,
      }
    })

    cy.on('mouseout', 'edge', () => {
      hoverEdge = null
      applySpotlight(null)
    })

    cy.on('tap', 'edge', (evt) => onEdgeTap(evt.target.data('rel_id')))

    cy.on('layoutstop', () => {
      applySelectionVisuals(false)
      if (selectedId) {
        centerOnNode(cy.getElementById(selectedId), false)
      }
    })

    return () => {
      cy.destroy()
      cy = null
    }
  })

  $effect(() => {
    const labelsOn = showEdgeLabels
    if (cy) cy.style(buildStyle(labelsOn))
  })

  $effect(() => {
    const _sel = selectedId
    applySelectionVisuals(true)
  })

  $effect(() => {
    const _hk = highlightKind
    if (!hoverNode && !hoverEdge) applyKindHighlight()
  })

  $effect(() => {
    const els = elements
    const _l = layout
    if (!cy) return
    untrack(() => {
      hoverNode = null
      hoverEdge = null
      cy.elements().remove()
      if (els && (els.nodes?.length || els.edges?.length)) {
        cy.add(JSON.parse(JSON.stringify(els)))
      }
      applySelectionVisuals(false)
      runLayout(true)
      applyKindHighlight()
    })
  })
</script>

<div class="graph-canvas" bind:this={container}></div>

<div class="canvas-tools">
  <button onclick={zoomIn} title="Zoom in">+</button>
  <button onclick={zoomOut} title="Zoom out">−</button>
  <button onclick={fitGraph} title="Fit all to screen">⊡</button>
  {#if selectedId}
    <button onclick={centerSelected} title="Center selected node">◎</button>
  {/if}
  <button onclick={() => runLayout(true)} title="Re-run layout">↻</button>
</div>

{#if hoverNode && !hoverEdge}
  <div
    class="float-tip"
    style="left:{Math.min(hoverNode.x + 18, (container?.clientWidth ?? 500) - 260)}px; top:{Math.max(12, hoverNode.y - 18)}px"
  >
    <div class="tip-title">
      <img class="mini-orb" src={orbSvgDataUri(hoverNode.kind, 'normal')} alt="" />
      <strong>{hoverNode.label}</strong>
    </div>
    <div class="tip-sub">
      <span class="pill-mini">{hoverNode.kind}</span>
      {#if hoverNode.layer && hoverNode.layer !== 'base'}
        <span class="pill-mini layer-pill">◫ {hoverNode.layer}</span>
      {/if}
      <span class="mono" style="color:#38bdf8">{hoverNode.outN} out →</span>
      <span class="mono" style="color:#c084fc">← {hoverNode.inN} in</span>
    </div>
    <div class="tip-hint">Click to inspect · Double-click to focus</div>
  </div>
{/if}

{#if hoverEdge}
  <div
    class="float-tip edge"
    style="left:{Math.min(hoverEdge.x + 18, (container?.clientWidth ?? 500) - 320)}px; top:{Math.max(12, hoverEdge.y - 14)}px"
  >
    <div class="tip-triple">
      <span>{hoverEdge.src}</span>
      <span class="tip-rel">—{hoverEdge.relation}→</span>
      <span>{hoverEdge.dst}</span>
    </div>
    {#if hoverEdge.rel_body}
      <div class="tip-def">{hoverEdge.rel_body}</div>
    {/if}
    <div class="tip-sub">
      <span class="badge {hoverEdge.status}">{hoverEdge.certainty || hoverEdge.status}</span>
      {#if hoverEdge.layer && hoverEdge.layer !== 'base'}
        <span class="pill-mini layer-pill">◫ {hoverEdge.layer}</span>
      {/if}
      <span class="mono">p {hoverEdge.judge_p == null ? '—' : Number(hoverEdge.judge_p).toFixed(3)}</span>
      {#if hoverEdge.source_count > 1}
        <span class="badge confirmed">{hoverEdge.source_count} sources</span>
      {/if}
      {#if hoverEdge.valid_from || hoverEdge.valid_until}
        <span class="badge temporal">⏱ {fmtValidWindow(hoverEdge.valid_from, hoverEdge.valid_until)}</span>
      {/if}
    </div>
    <div class="tip-hint">Click edge to inspect relation node</div>
  </div>
{/if}
