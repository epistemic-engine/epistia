//! Phase 2: k-hop expansion — depth order, status filtering, relation-scoped
//! traversal, inverse-aware walking (D24/D25), decay ordering. Pure graph:
//! no embedder needed (D18).

use epistia::{Epistia, Decay, Edge, EdgeStatus, ExpandOpts, Node, Result};

async fn setup() -> Epistia {
    Epistia::builder().sqlite(":memory:").namespace("a").build().await.unwrap()
}

fn confirmed(src: &str, rel: &str, dst: &str) -> Edge {
    Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(src, rel, dst) }
}

async fn chain() -> (Epistia, String, String, String, String) {
    let c = setup().await;
    let a = c.add_node(Node::new("entity", "A", "")).await.unwrap();
    let b = c.add_node(Node::new("entity", "B", "")).await.unwrap();
    let d = c.add_node(Node::new("entity", "C", "")).await.unwrap();
    let r = c.add_node(Node::new("relation", "runs on", "hosted on")).await.unwrap();
    c.add_edge(confirmed(&a, &r, &b)).await.unwrap();
    c.add_edge(confirmed(&b, &r, &d)).await.unwrap();
    (c, a, b, d, r)
}

#[tokio::test]
async fn depth_ordered_rings() {
    let (c, a, b, d, _r) = chain().await;
    let sub = c.expand(ExpandOpts::from(&[&a]).hops(2)).await.unwrap();
    let ids: Vec<&str> = sub.nodes.iter().map(|n| n.id.as_str()).collect();
    assert_eq!(ids, vec![a.as_str(), b.as_str(), d.as_str()]);
    let depths: Vec<u32> = sub.nodes.iter().map(|n| n.depth).collect();
    assert_eq!(depths, vec![0, 1, 2]);
    assert_eq!(sub.edges.len(), 2);
    // hops limit cuts the second ring
    let sub1 = c.expand(ExpandOpts::from(&[&a]).hops(1)).await.unwrap();
    assert_eq!(sub1.nodes.len(), 2);
}

#[tokio::test]
async fn proposed_excluded_by_default() {
    let c = setup().await;
    let a = c.add_node(Node::new("entity", "A", "")).await.unwrap();
    let b = c.add_node(Node::new("entity", "B", "")).await.unwrap();
    let r = c.add_node(Node::new("relation", "runs on", "")).await.unwrap();
    c.add_edge(Edge::proposed(&a, &r, &b)).await.unwrap();
    let sub = c.expand(ExpandOpts::from(&[&a])).await.unwrap();
    assert_eq!(sub.nodes.len(), 1); // only the seed
    let sub2 = c.expand(ExpandOpts::from(&[&a]).include_proposed(true)).await.unwrap();
    assert_eq!(sub2.nodes.len(), 2);
}

#[tokio::test]
async fn via_filters_relations() {
    let c = setup().await;
    let a = c.add_node(Node::new("entity", "A", "")).await.unwrap();
    let b = c.add_node(Node::new("entity", "B", "")).await.unwrap();
    let d = c.add_node(Node::new("entity", "C", "")).await.unwrap();
    let r1 = c.add_node(Node::new("relation", "runs on", "")).await.unwrap();
    let r2 = c.add_node(Node::new("relation", "part of", "")).await.unwrap();
    c.add_edge(confirmed(&a, &r1, &b)).await.unwrap();
    c.add_edge(confirmed(&a, &r2, &d)).await.unwrap();
    let sub = c.expand(ExpandOpts::from(&[&a]).via(&[&r1])).await.unwrap();
    let ids: Vec<&str> = sub.nodes.iter().map(|n| n.id.as_str()).collect();
    assert_eq!(ids, vec![a.as_str(), b.as_str()]);
}

#[tokio::test]
async fn inverse_aware_traversal() -> Result<()> {
    let c = setup().await;
    let a = c.add_node(Node::new("entity", "Mimir", "")).await?;
    let b = c.add_node(Node::new("entity", "Sindri", "")).await?;
    let runs_on = c.add_node(Node::new("relation", "runs on", "subject hosted on object")).await?;
    let hosts = c.add_node(Node::new("relation", "hosts", "object provides environment for subject")).await?;
    // stored direction: Sindri —hosts→ Mimir
    c.add_edge(confirmed(&b, &hosts, &a)).await?;
    // judged inverse pair (P5b writes these in Phase 4; here directly)
    c.store().add_inverse(&runs_on, &hosts, 1.0, None).await?;

    // asking "runs on" FROM Mimir reaches Sindri only through the flip
    let sub = c.expand(ExpandOpts::from(&[&a]).via(&[&runs_on]).follow_inverses(true)).await?;
    assert!(sub.nodes.iter().any(|n| n.id == b));
    // without inverses the knowledge is invisible to the directed walk
    let sub2 = c.expand(ExpandOpts::from(&[&a]).via(&[&runs_on])).await?;
    assert_eq!(sub2.nodes.len(), 1);
    // forward from Sindri via hosts works without any flip
    let sub3 = c.expand(ExpandOpts::from(&[&b]).via(&[&hosts])).await?;
    assert!(sub3.nodes.iter().any(|n| n.id == a));
    Ok(())
}

#[tokio::test]
async fn decay_orders_edges() {
    let raw = epistia::SqliteStore::open_in_memory().unwrap();
    let c = Epistia::builder()
        .store(std::sync::Arc::new(raw.clone()))
        .namespace("a")
        .build()
        .await
        .unwrap();
    let a = c.add_node(Node::new("entity", "A", "")).await.unwrap();
    let b = c.add_node(Node::new("entity", "B", "")).await.unwrap();
    let d = c.add_node(Node::new("entity", "C", "")).await.unwrap();
    let r = c.add_node(Node::new("relation", "runs on", "")).await.unwrap();
    let e1 = c.add_edge(Edge { weight: 0.9, ..confirmed(&a, &r, &b) }).await.unwrap();
    let e2 = c.add_edge(Edge { weight: 0.3, ..confirmed(&a, &r, &d) }).await.unwrap();
    // default: no decay policy — confidence/weight only
    let sub = c.expand(ExpandOpts::from(&[&a])).await.unwrap();
    assert_eq!(sub.edges[0].id, e1);
    // age e1 by 60 days; half-life 30 → 0.9 * 0.25 = 0.225 < 0.3
    raw.conn().execute(
        "UPDATE edge SET created_at = strftime('%Y-%m-%dT%H:%M:%fZ','now','-60 days') WHERE id = ?1",
        [&e1],
    ).unwrap();
    let sub2 = c.expand_with(ExpandOpts::from(&[&a]), Decay { half_life_days: Some(30.0) }).await.unwrap();
    assert_eq!(sub2.edges[0].id, e2);
}

#[tokio::test]
async fn foreign_seeds_cannot_leak_other_namespaces() {
    let c = setup().await; // namespace a
    let foreign = c.store().add_node("b", Node::new("entity", "Foreign", "")).await.unwrap();
    let fb = c.store().add_node("b", Node::new("entity", "ForeignChild", "")).await.unwrap();
    let fr = c.store().add_node("b", Node::new("relation", "runs on", "")).await.unwrap();
    c.store().add_edge("b", confirmed(&foreign, &fr, &fb)).await.unwrap();
    // seeds are namespace-scoped: a foreign id yields nothing through this facade
    let sub = c.expand(ExpandOpts::from(&[&foreign])).await.unwrap();
    assert!(sub.nodes.is_empty());
}

#[tokio::test]
async fn bidirectional_expand_reaches_incoming_neighbors_without_flipping_edges() {
    let c = setup().await;
    let model = c.add_node(Node::new("entity", "GPT-4o-mini", "LLM")).await.unwrap();
    let lightrag = c.add_node(Node::new("entity", "LightRAG", "Graph RAG")).await.unwrap();
    let mem0g = c.add_node(Node::new("entity", "Mem0g", "Graph memory")).await.unwrap();
    let rel = c.relation("configured_with", "System uses model").await.unwrap();
    c.add_edge(confirmed(&lightrag, &rel, &model)).await.unwrap();
    c.add_edge(confirmed(&mem0g, &rel, &model)).await.unwrap();

    // Default directed expand from target node sees 0 incoming edges.
    let directed = c.expand(ExpandOpts::from(&[&model]).hops(1)).await.unwrap();
    assert_eq!(directed.nodes.len(), 1);
    assert!(directed.edges.is_empty());

    // Bidirectional expand from target node reaches both incoming systems while preserving src -> dst.
    let bidir = c
        .expand(ExpandOpts::from(&[&model]).hops(1).bidirectional(true))
        .await
        .unwrap();
    assert_eq!(bidir.nodes.len(), 3);
    assert_eq!(bidir.edges.len(), 2);
    assert!(bidir.edges.iter().all(|e| e.dst == model));
}

#[tokio::test]
async fn ppr_surfaces_bridging_entity_and_weights_rare_seeds_via_node_specificity() {
    use epistia::PprOpts;

    let c = setup().await;
    // Classic HippoRAG path-finding graph:
    //   Stanford <---[affiliated_with]--- Thomas Sudhof ---[researches]---> Alzheimer's
    //   Stanford <---[affiliated_with]--- Other Prof
    //   Alzheimer's is mentioned in 4 sources (generic); Stanford in 1 source (specific).
    let stanford = c.add_node(Node::new("entity", "Stanford", "University")).await.unwrap();
    let alzh = c.add_node(Node::new("concept", "Alzheimer's", "Disease")).await.unwrap();
    let thomas = c.add_node(Node::new("entity", "Thomas Sudhof", "Professor")).await.unwrap();
    let other = c.add_node(Node::new("entity", "Other Prof", "Unrelated")).await.unwrap();
    let r_aff = c.relation("affiliated_with", "Person works at org").await.unwrap();
    let r_res = c.relation("researches", "Person studies topic").await.unwrap();
    c.add_edge(confirmed(&thomas, &r_aff, &stanford)).await.unwrap();
    c.add_edge(confirmed(&thomas, &r_res, &alzh)).await.unwrap();
    c.add_edge(confirmed(&other, &r_aff, &stanford)).await.unwrap();

    // Give Alzheimer's 4 distinct sources and Stanford 1 source so Stanford has 4x higher specificity.
    for i in 0..4 {
        let sid = c.add_source(&format!("file:///doc{i}.md"), None, &format!("doc {i}")).await.unwrap();
        c.add_mention(&alzh, &sid, 0, 5).await.unwrap();
        if i == 0 {
            c.add_mention(&stanford, &sid, 0, 5).await.unwrap();
        }
    }

    let res = c.ppr(PprOpts::from(&[&stanford, &alzh]).top_k(10)).await.unwrap();
    let map: std::collections::HashMap<_, _> = res
        .hits
        .iter()
        .map(|h| (h.label.as_str(), (h.score, h.specificity)))
        .collect();
    // Bridging entity Thomas Sudhof (connected to BOTH seeds) must outrank Other Prof (connected to 1 seed)!
    assert!(
        map["Thomas Sudhof"].0 > map["Other Prof"].0,
        "expected bridging node Thomas Sudhof to outrank Other Prof: {:?}",
        res.hits
    );
    // Node specificity: Stanford (1 source -> 1.0) > Alzheimer's (4 sources -> 0.25)
    assert!((map["Stanford"].1 - 1.0).abs() < 1e-6);
    assert!((map["Alzheimer's"].1 - 0.25).abs() < 1e-6);
    assert!(map["Stanford"].0 > map["Alzheimer's"].0);
    // Induced subgraph includes the confirmed edges connecting the ranked nodes
    assert_eq!(res.subgraph.edges.len(), 3);
}

#[tokio::test]
async fn tentative_edges_participate_damped_while_low_and_strict_filter_cleanly() {
    use epistia::PprOpts;

    let c = setup().await;
    let seed = c.add_node(Node::new("entity", "Seed", "")).await.unwrap();
    let conf_n = c.add_node(Node::new("entity", "ConfirmedNeighbor", "")).await.unwrap();
    let tent_n = c.add_node(Node::new("entity", "TentativeNeighbor", "")).await.unwrap();
    let low_n = c.add_node(Node::new("entity", "LowNeighbor", "")).await.unwrap();
    let unj_n = c.add_node(Node::new("entity", "UnjudgedNeighbor", "")).await.unwrap();
    let rel = c.add_node(Node::new("relation", "uses", "")).await.unwrap();

    let e_conf = c.add_edge(Edge::proposed(&seed, &rel, &conf_n)).await.unwrap();
    let e_tent = c.add_edge(Edge::proposed(&seed, &rel, &tent_n)).await.unwrap();
    let e_low = c.add_edge(Edge::proposed(&seed, &rel, &low_n)).await.unwrap();
    let _e_unj = c.add_edge(Edge::proposed(&seed, &rel, &unj_n)).await.unwrap();

    c.store().set_edge_judgement("a", &e_conf, 0.85, "confirmed").await.unwrap();
    c.store().set_edge_judgement("a", &e_tent, 0.62, "tentative").await.unwrap();
    c.store().set_edge_judgement("a", &e_low, 0.42, "tentative").await.unwrap();

    // Default expand: includes confirmed (0.85) + tentative (0.62), excludes low (0.42) & unjudged
    let sub = c.expand(ExpandOpts::from(&[&seed]).hops(1)).await.unwrap();
    let labels: Vec<&str> = sub.nodes.iter().map(|n| n.label.as_str()).collect();
    assert!(labels.contains(&"ConfirmedNeighbor"));
    assert!(labels.contains(&"TentativeNeighbor"));
    assert!(!labels.contains(&"LowNeighbor"));
    assert!(!labels.contains(&"UnjudgedNeighbor"));
    // Confirmed edge outranks tentative edge in score (0.85 vs 0.62^2 = 0.3844)
    assert_eq!(sub.edges[0].id, e_conf);
    assert_eq!(sub.edges[1].id, e_tent);

    // PPR: confirmed neighbor strictly outranks tentative neighbor
    let ppr = c.ppr(PprOpts::from(&[&seed]).top_k(10)).await.unwrap();
    let scores: std::collections::HashMap<_, _> =
        ppr.hits.iter().map(|h| (h.label.as_str(), h.score)).collect();
    assert!(scores["ConfirmedNeighbor"] > scores["TentativeNeighbor"]);
    assert!(!scores.contains_key("LowNeighbor"));

    // Explicit strict_confirmed excludes tentative
    let strict = c.expand(ExpandOpts::from(&[&seed]).hops(1).strict_confirmed(true)).await.unwrap();
    let strict_labels: Vec<&str> = strict.nodes.iter().map(|n| n.label.as_str()).collect();
    assert!(strict_labels.contains(&"ConfirmedNeighbor"));
    assert!(!strict_labels.contains(&"TentativeNeighbor"));

    // Low-confidence fallback threshold (0.30) surfaces LowNeighbor while still excluding unjudged
    let low_sub = c.expand(ExpandOpts::from(&[&seed]).hops(1).min_tentative_p(Some(0.30))).await.unwrap();
    let low_labels: Vec<&str> = low_sub.nodes.iter().map(|n| n.label.as_str()).collect();
    assert!(low_labels.contains(&"LowNeighbor"));
    assert!(!low_labels.contains(&"UnjudgedNeighbor"));
}
