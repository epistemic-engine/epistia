//! Build a demo graph FROM the Epistia View design document (v0.5).
//! Hand-authored ingestion — exactly what the core supports without a
//! generator ("use the core with hand-authored nodes", §2). The future
//! ingestion layer will automate this extraction.
//!
//!   cargo run -p epistia-view --example view_doc -- /tmp/epistia-demo/view-doc.db
//!
//! Dogfoods the whole pipeline live: batched embeddings (D32), P5/P5b
//! canonicalization (with a deliberate synonym + inverse pair), P1
//! entailment over proposed edges (D45 status policy), decision log (D8).

use epistia::{Epistia, Edge, Node};

#[tokio::main]
async fn main() -> epistia::Result<()> {
    let path = std::env::args().nth(1).unwrap_or_else(|| "/tmp/epistia-demo/view-doc.db".into());
    if let Some(parent) = std::path::Path::new(&path).parent() {
        std::fs::create_dir_all(parent)?;
    }
    let c = Epistia::builder()
        .sqlite(&path)
        .namespace("epistia-view")
        .embedder(epistia::embed::ollama("http://127.0.0.1:11434", "qwen3-embedding:4b", 1024))
        .judge(epistia::judge::systemone("http://127.0.0.1:11434", "kev:9b-nvfp4", None))
        .build()
        .await?;

    // -- nodes: bodies carry the facts the judge must verify (Phase 4 lesson) --
    let n = |id: &str, kind: &str, label: &str, body: &str| Node::new(kind, label, body).id(id).slug(id);
    let nodes = vec![
        n("doc", "document", "Epistia View", "Design document v0.5 (2026-11-21) for Epistia View. Records decisions VD1-VD9, open questions VQ1-VQ9, options A-F and roadmap phases V0-V4 for a human-facing inspector of Epistia graphs."),
        // architecture
        n("view-crate", "entity", "epistia-view crate", "The view/ sibling crate in the Epistia monorepo (VD1). A client of the Epistia core, never a dependency of it. Contains the service layer, the mountable axum router and the standalone binary."),
        n("service", "concept", "service layer", "Read-only functions over the core facade with explicit namespaces. A component of the epistia-view crate; backs the axum handlers, the standalone binary and the future Tauri shell."),
        n("router", "concept", "mountable axum router", "epistia_view::router(Arc<Epistia>, Options) returns an axum Router with JSON API and embedded SPA. A component of the epistia-view crate; uses the service layer; a host project nests it in about two lines (VD7)."),
        n("binary", "concept", "standalone binary", "epistia-view <db> [--bind] [--port] [--token]. A component of the epistia-view crate; uses the mountable router and the db sidecar for provider discovery; ships as one binary with embedded assets (VD2)."),
        n("spa", "entity", "Svelte 5 SPA", "The frontend of Epistia View, built with Svelte 5 runes and Vite (VQ2 resolved to Svelte). A component of the epistia-view crate. Uses Cytoscape.js for graph rendering and the token security flow. Contains the panels: Explore, Node detail, Decision inspector, Reason inspector, Vocabulary, Review queue, Contradictions, Stats."),
        n("cytoscape", "entity", "Cytoscape.js", "Graph renderer chosen in VD6 for the Svelte 5 SPA. Concentric-by-depth layout mirrors expand semantics; cose alternative; Sigma.js is the fallback if scale demands."),
        n("tauri", "concept", "Tauri shell", "Planned V4 desktop shell (VQ1 resolved: both shells, web first). Depends on the service layer, wrapping it with invoke commands; same frontend via a transport adapter."),
        n("sidecar", "concept", "db sidecar", "<dbfile>.yaml travels with the database (core D46, VD9). Supplies embedder/judge endpoints so any client discovers providers automatically; the db meta stays the referee (D17). Used by the standalone binary."),
        n("core", "entity", "Epistia core", "The deterministic Rust crate: knowledge graph, hybrid search and judge reasoning over one SQLite file. The epistia-view crate depends on it; View is a client layer, like Ingestion."),
        n("auth", "concept", "token security (VD8)", "Non-localhost binds require a bearer token (--token or EPISTIA_VIEW_TOKEN); the SPA accepts ?token= on first load. Used by the standalone binary and the Svelte 5 SPA. Headless-first because Epistia runs on machines like Sindri."),
        n("decision-log", "concept", "decision log", "The core's decision table: every judge call with state sha256 and raw request/response (D8), replayable. Inspected by the Decision inspector and the Reason inspector."),
        n("vocabulary", "concept", "relation vocabulary", "The emerged relation vocabulary: relation nodes with prose definitions, alias merges and inverse pairs, per namespace. Inspected by the Vocabulary panel."),
        n("margin-gate", "concept", "margin gate", "D36/D40: every judgement is gated; BelowMargin answers are flagged and returned, the caller decides (D39). Inspected by the Review queue, where the human is the caller."),
        // panels
        n("explore", "concept", "Explore panel", "Panel of the Svelte 5 SPA. Search-first navigation (VD4): hybrid recall results with rrf/via/p_relevant badges; click a node to explore its k-hop neighborhood. Inspects the Epistia core graph."),
        n("node-detail", "concept", "Node detail panel", "Panel of the Svelte 5 SPA. Shows body, kind, slug, incident edges with judge_p and status, provenance mentions and decision history. Inspects the Epistia core graph."),
        n("decision-inspector", "concept", "Decision inspector", "V2 flagship panel (VD5) of the Svelte 5 SPA. Renders the exact state the judge saw, full probability distributions, margin/gate, one-click replay with diff. Inspects the decision log."),
        n("reason-inspector", "concept", "Reason inspector", "V2 panel of the Svelte 5 SPA. Runs reason(query) live: funnel, expansion, pruned nodes ghosted, choice distribution, winner. Inspects the decision log."),
        n("vocabulary-panel", "concept", "Vocabulary panel", "Panel of the Svelte 5 SPA. Relations with definitions, alias chains (merges), inverse pairs; fork detection planned. Inspects the relation vocabulary."),
        n("review-queue", "concept", "Review queue", "V3 panel of the Svelte 5 SPA. BelowMargin edges and answers awaiting human decision — the human is the caller D39 deferred to. Inspects the margin gate flags."),
        n("contradictions-panel", "concept", "Contradictions panel", "Panel of the Svelte 5 SPA. Unresolved contradiction pairs side by side with evidence. Inspects the Epistia core graph."),
        n("stats-panel", "concept", "Stats panel", "Panel of the Svelte 5 SPA. Counts by kind/status, vocabulary size, decision volume, gate flag rate over time. Inspects the Epistia core graph."),
        // decisions
        n("vd1", "fact", "VD1", "Decision recorded in Epistia View: View is a sibling crate (view/), a client of the core, never a dependency of it — same discipline as Ingestion."),
        n("vd2", "fact", "VD2", "Decision recorded in Epistia View: axum JSON API + SPA frontend shipped as one binary with embedded assets."),
        n("vd3", "fact", "VD3", "Decision recorded in Epistia View: read-only by default; debug actions explicit and through the core API only, never direct SQL writes."),
        n("vd4", "fact", "VD4", "Decision recorded in Epistia View: neighborhood-centric, search-first navigation; no whole-graph hairball; Obsidian local graph is the UX metaphor."),
        n("vd5", "fact", "VD5", "Decision recorded in Epistia View: the decision/provenance inspector is the flagship feature — rendered states, distributions, replay with diff."),
        n("vd6", "fact", "VD6", "Decision recorded in Epistia View: Cytoscape.js as initial renderer behind a swappable interface; Sigma.js fallback at scale."),
        n("vd7", "fact", "VD7", "Decision recorded in Epistia View: View is an embeddable building block — mountable axum Router plus standalone binary; host projects nest it in about two lines and pass their own Epistia instance."),
        n("vd8", "fact", "VD8", "Decision recorded in Epistia View: headless-first deployment and security; the web shell is primary; non-localhost binds require a bearer token. Resolves VQ1 (both shells, web first; Tauri planned in V4)."),
        n("vd9", "fact", "VD9", "Decision recorded in Epistia View: View discovers providers through the db sidecar (core D46); shows the meta-vs-sidecar compatibility check; reads its own view: section."),
        // questions
        n("vq1", "concept", "VQ1", "Open question in Epistia View: web-only, Tauri desktop, or both? Resolved by owner 2026-11-21: both, web first (see VD8)."),
        n("vq2", "concept", "VQ2", "Open question in Epistia View: frontend framework and renderer. Resolved 2026-11-21: Svelte 5 + Vite + Cytoscape.js."),
        n("vq3", "concept", "VQ3", "Open question in Epistia View: who may use debug mode? Recommendation: local flag is enough; remote needs token plus explicit enable."),
        n("vq4", "concept", "VQ4", "Open question in Epistia View: scale target. Inherits core Q5; neighborhood-first is safe at any scale."),
        n("vq5", "concept", "VQ5", "Open question in Epistia View: remote access and auth. Refined by VD8: non-localhost binds require a bearer token; reverse-proxy friendly."),
        n("vq6", "concept", "VQ6", "Open question in Epistia View: relation to the Obsidian projection (core Q6). Recommendation: View first; exports can feed a vault projection later."),
        n("vq7", "concept", "VQ7", "Open question in Epistia View: live reason/replay from the UI costs judge calls. Recommendation: acceptable, every call logged (D8); show cost hints."),
        n("vq8", "concept", "VQ8", "Open question in Epistia View: one store at a time or several? Recommendation: one store with a namespace switcher; multi-store later."),
        n("vq9", "concept", "VQ9", "Open question in Epistia View: providers required? No — degraded modes inherit (D18): browsing, text search and archive viewing work with zero providers."),
        // options
        n("opt-a", "concept", "Option A", "Option in Epistia View: Rust sibling crate with axum API + SPA, single binary. Recommended and built as V1."),
        n("opt-b", "concept", "Option B", "Option in Epistia View: Tauri desktop app. Wraps option A later without redesign; planned V4 shell."),
        n("opt-c", "concept", "Option C", "Option in Epistia View: pure browser SQLite (sql.js). Rejected: cannot run vec0/embedder/judge, so pipeline debugging is impossible."),
        n("opt-d", "concept", "Option D", "Option in Epistia View: Obsidian plugin. Deferred: couples View to Obsidian and still needs a bridge; better as a later projection (Q6)."),
        n("opt-e", "concept", "Option E", "Option in Epistia View: existing tools (Datasette, Gephi, Neo4j Browser). Prior art and stopgap export, not the tool: no core integration or reasoning debug."),
        n("opt-f", "concept", "Option F", "Option in Epistia View: MCP surface only. Agent-facing, complementary, not a human-visual substitute."),
        // roadmap
        n("v0", "concept", "V0 Decide", "Roadmap phase in Epistia View: this document, owner decisions, prior art evaluation. Done."),
        n("v1", "concept", "V1 Explorer", "Roadmap phase in Epistia View: read-only explorer — service layer, mountable router, standalone binary, search, neighborhood, node detail, stats. Done 2026-11-21."),
        n("v2", "concept", "V2 Understanding", "Roadmap phase in Epistia View: decision inspector + reason inspector (rendered states, distributions, pruned ghosts, replay diff). Next."),
        n("v3", "concept", "V3 Debug actions", "Roadmap phase in Epistia View: --allow-debug; review queue actions, entail selection, recanonicalize, unmerge."),
        n("v4", "concept", "V4 Reach", "Roadmap phase in Epistia View: export (GraphML/JSON), Tauri shell (planned per owner), multi-store, polish."),
        n("v1-built", "event", "V1 built (2026-11-21)", "Milestone: V1 read-only explorer built and verified live; 69 workspace tests green; implements the V1 Explorer phase."),
    ];
    let ids = c.add_nodes(nodes).await?;
    println!("nodes: {}", ids.len());

    // -- relations via P5/P5b live (canonicalization dogfood) --
    let part_of = c.relation("part of", "The subject is a component or section of the object.").await?;
    let uses = c.relation("uses", "The subject employs the object as technology or mechanism.").await?;
    let records = c.relation("records", "The subject document records the object decision, question or option.").await?;
    let resolves = c.relation("resolves", "The subject decision answers the object open question.").await?;
    let inspects = c.relation("inspects", "The subject panel displays or debugs the object artifact.").await?;
    let depends = c.relation("depends on", "The subject requires the object to function.").await?;
    let succeeds = c.relation("succeeds", "The subject phase comes after the object phase in the roadmap.").await?;
    let implements = c.relation("implements", "The subject milestone or component realizes the object plan or feature.").await?;
    // deliberate synonym: should merge into 'part of' (alias, D21)
    let component_of = c.relation("component of", "The subject is a component of the object; a part of it.").await?;
    // deliberate inverse: should link to 'uses' (D24)
    // relation() is now a plain create (D20 superseded, Manage MD1): no
    // judge call, no merge. 'component of' stays a separate free-text relation;
    // near-line tag assignment (Manage P2) will organize synonyms later.
    let used_by = c.relation("used by", "The subject is employed by the object as technology or mechanism.").await?;
    let _ = &component_of;

    // Hand-authored inverse pairs (D24): hub nodes (doc, spa, view-crate)
    // have mostly INCOMING edges; without inverses they are invisible to a
    // directed walk from the hub — exactly the situation D24 describes.
    // P5b missed 'used by' live (Kev chose 'none' at 0.369), so the pairs
    // are recorded explicitly here; judge_p 1.0 = hand-authored, no decision.
    let has_part = c.add_node(Node::new("relation", "has part", "The object is a component or section of the subject.").id("rel-has-part")).await?;
    let recorded_in = c.add_node(Node::new("relation", "recorded in", "The subject decision, question or option is recorded in the object document.").id("rel-recorded-in")).await?;
    let inspected_by = c.add_node(Node::new("relation", "inspected by", "The subject artifact is displayed or debugged by the object panel.").id("rel-inspected-by")).await?;
    let resolved_by = c.add_node(Node::new("relation", "resolved by", "The subject open question is answered by the object decision.").id("rel-resolved-by")).await?;
    let precedes = c.add_node(Node::new("relation", "precedes", "The subject phase comes before the object phase in the roadmap.").id("rel-precedes")).await?;
    let store = c.store();
    store.add_inverse(&part_of, &has_part, 1.0, None).await?;
    store.add_inverse(&records, &recorded_in, 1.0, None).await?;
    store.add_inverse(&inspects, &inspected_by, 1.0, None).await?;
    store.add_inverse(&resolves, &resolved_by, 1.0, None).await?;
    store.add_inverse(&succeeds, &precedes, 1.0, None).await?;
    store.add_inverse(&uses, &used_by, 1.0, None).await?;
    println!("inverse pairs registered: 6 (hand-authored)");

    // -- proposed edges; P1 will judge them live --
    let mut edges = Vec::new();
    let mut e = |src: &str, r: &String, dst: &str| {
        edges.push(Edge::proposed(src, r, dst));
    };
    // part of (one via the synonym alias — edge_resolved must follow it)
    e("service", &component_of, "view-crate");
    for x in ["router", "binary", "spa"] { e(x, &part_of, "view-crate"); }
    for p in ["explore", "node-detail", "decision-inspector", "reason-inspector", "vocabulary-panel", "review-queue", "contradictions-panel", "stats-panel"] {
        e(p, &part_of, "spa");
    }
    // uses / depends on
    e("spa", &uses, "cytoscape");
    e("binary", &uses, "sidecar");
    e("binary", &uses, "auth");
    e("spa", &uses, "auth");
    e("router", &uses, "service");
    e("view-crate", &depends, "core");
    e("tauri", &depends, "service");
    e("core", &used_by, "view-crate"); // inverse direction: core is used by view-crate
    // records
    for d in ["vd1","vd2","vd3","vd4","vd5","vd6","vd7","vd8","vd9"] { e("doc", &records, d); }
    for q in ["vq1","vq2","vq3","vq4","vq5","vq6","vq7","vq8","vq9"] { e("doc", &records, q); }
    for o in ["opt-a","opt-b","opt-c","opt-d","opt-e","opt-f"] { e("doc", &records, o); }
    // resolves / inspects / succeeds / implements
    e("vd8", &resolves, "vq1");
    e("decision-inspector", &inspects, "decision-log");
    e("reason-inspector", &inspects, "decision-log");
    e("vocabulary-panel", &inspects, "vocabulary");
    e("review-queue", &inspects, "margin-gate");
    for p in ["explore", "node-detail", "contradictions-panel", "stats-panel"] { e(p, &inspects, "core"); }
    e("v1", &succeeds, "v0");
    e("v2", &succeeds, "v1");
    e("v3", &succeeds, "v2");
    e("v4", &succeeds, "v3");
    e("v1-built", &implements, "v1");

    let n_edges = edges.len();
    for edge in edges {
        c.add_edge(edge).await?;
    }
    println!("proposed edges: {n_edges} — running P1 entailment (live Kev)…");
    let results = c.entail_pending(epistia::ReasonOpts::default()).await?;
    let mut conf = 0; let mut rej = 0; let mut prop = 0;
    for r in &results {
        match r.status {
            epistia::EdgeStatus::Confirmed => conf += 1,
            epistia::EdgeStatus::Rejected => rej += 1,
            epistia::EdgeStatus::Proposed
            | epistia::EdgeStatus::Tentative
            | epistia::EdgeStatus::Superseded => prop += 1,
        }
        if r.status != epistia::EdgeStatus::Confirmed {
            println!("  {} {:?} p={:.3} gate={:?}", r.edge_id, r.status, r.answer.probability, r.answer.gate);
        }
    }
    println!("P1: {conf} confirmed, {rej} rejected, {prop} still proposed (BelowMargin)");

    // sidecar for future opens (D46)
    std::fs::write(
        format!("{path}.yaml"),
        "embedder:\n  base_url: http://127.0.0.1:11434\n  model: qwen3-embedding:4b\n  dim: 1024\njudge:\n  base_url: http://127.0.0.1:11434\n  model: kev:9b-nvfp4\n",
    )?;
    println!("done: {path} (+ sidecar)");
    Ok(())
}
