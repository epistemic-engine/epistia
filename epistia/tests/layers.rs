//! Overlay layers (Schema v7): metadata CRUD, read-only guards, cross-layer
//! edges, layer-filtered recall/expand/PPR, and idempotent cross-DB `import_layer`.

use epistia::{
    Epistia, Decay, Edge, EdgeStatus, ExpandOpts, LayerMeta, Node, NodeUpdate, PprOpts, RecallOpts,
};

#[tokio::test]
async fn layer_crud_readonly_guard_and_cross_layer_traversal() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("demo")
        .build()
        .await
        .unwrap();

    // Base layer nodes
    let doc = c
        .add_node(Node::new("entity", "Article 1", "Primary source text about alpha metric"))
        .await
        .unwrap();
    let rel_ref = c
        .add_node(Node::new("relation", "references", "Subject references object"))
        .await
        .unwrap();

    // Register a writable overlay layer and add a node + cross-layer edge into base
    c.upsert_layer(LayerMeta {
        name: "concepts".into(),
        label: Some("Concepts".into()),
        color: Some("#f59e0b".into()),
        description: Some("Derived model concepts".into()),
        readonly: false,
        source_ref: None,
        sort_order: 10,
    })
    .await
    .unwrap();

    let concept = c
        .add_node(
            Node::new("concept", "Alpha Metric", "Derived input parameter for alpha metric")
                .layer("concepts"),
        )
        .await
        .unwrap();

    // Cross-layer edge owned by "concepts" pointing to "base"
    c.add_edge(Edge {
        status: EdgeStatus::Confirmed,
        ..Edge::proposed(&concept, &rel_ref, &doc).layer("concepts")
    })
    .await
    .unwrap();

    // Register a read-only layer
    c.upsert_layer(LayerMeta {
        name: "ref-types".into(),
        label: Some("Reference Types".into()),
        color: Some("#8b5cf6".into()),
        description: None,
        readonly: true,
        source_ref: Some("external.db#types".into()),
        sort_order: 20,
    })
    .await
    .unwrap();

    assert!(c.layer_is_readonly("ref-types").await.unwrap());
    assert!(!c.layer_is_readonly("concepts").await.unwrap());

    // Direct writes to a read-only layer are refused
    assert!(c
        .add_node(Node::new("type", "Currency", "EUR").layer("ref-types"))
        .await
        .is_err());
    assert!(c
        .add_edge(Edge::proposed(&concept, &rel_ref, &doc).layer("ref-types"))
        .await
        .is_err());

    // list_layers reports base + concepts + ref-types in sort_order with live counts
    let layers = c.list_layers().await.unwrap();
    let names: Vec<&str> = layers.iter().map(|l| l.name.as_str()).collect();
    assert_eq!(names, vec!["base", "concepts", "ref-types"]);
    assert_eq!(layers[0].node_count, 1); // Article 1 (relation nodes excluded from content count)
    assert_eq!(layers[1].node_count, 1); // Alpha Metric
    assert_eq!(layers[1].edge_count, 1);
    assert!(layers[2].readonly);

    // Layer-filtered recall
    let all_hits = c
        .recall("alpha metric", RecallOpts::text_only(10))
        .await
        .unwrap();
    assert_eq!(all_hits.len(), 2);

    let base_hits = c
        .recall("alpha metric", RecallOpts::text_only(10).layers(&["base"]))
        .await
        .unwrap();
    assert_eq!(base_hits.len(), 1);
    assert_eq!(base_hits[0].id, doc);

    let concept_hits = c
        .recall(
            "alpha metric",
            RecallOpts::text_only(10).layers(&["concepts"]),
        )
        .await
        .unwrap();
    assert_eq!(concept_hits.len(), 1);
    assert_eq!(concept_hits[0].id, concept);

    // Layer-filtered expand & PPR
    let base_only_sub = c
        .expand(
            ExpandOpts::from(&[doc.as_str()])
                .hops(2)
                .bidirectional(true)
                .layers(&["base"]),
        )
        .await
        .unwrap();
    assert_eq!(base_only_sub.nodes.len(), 1);
    assert!(base_only_sub.edges.is_empty());

    let stacked_sub = c
        .expand(
            ExpandOpts::from(&[doc.as_str()])
                .hops(2)
                .bidirectional(true)
                .layers(&["base", "concepts"]),
        )
        .await
        .unwrap();
    assert_eq!(stacked_sub.nodes.len(), 2);
    assert_eq!(stacked_sub.edges.len(), 1);
    assert_eq!(stacked_sub.edges[0].layer, "concepts");

    let ppr_base = c
        .store()
        .ppr_rank(
            "demo",
            &PprOpts::from(&[doc.as_str()]).layers(&["base"]),
            &Decay::default(),
        )
        .await
        .unwrap();
    assert_eq!(ppr_base.hits.len(), 1);

    let ppr_stacked = c
        .store()
        .ppr_rank(
            "demo",
            &PprOpts::from(&[doc.as_str()]).layers(&["base", "concepts"]),
            &Decay::default(),
        )
        .await
        .unwrap();
    assert_eq!(ppr_stacked.hits.len(), 2);

    // Deleting "base" is refused; deleting "concepts" cleans its nodes and edges
    assert!(c.delete_layer("base").await.is_err());
    let (n_del, e_del) = c.delete_layer("concepts").await.unwrap();
    assert_eq!(n_del, 1);
    assert_eq!(e_del, 1);
    assert!(c.store().get_node("demo", &concept).await.unwrap().is_none());
    assert!(c.store().get_node("demo", &doc).await.unwrap().is_some());
}

#[tokio::test]
async fn import_layer_sync_preserves_uuids_and_cross_layer_edges() {
    // External reference graph (e.g. a domain type system)
    let ext = Epistia::builder()
        .sqlite(":memory:")
        .namespace("types")
        .build()
        .await
        .unwrap();
    let t_eur = ext
        .add_node(Node::new("type", "MoneyEUR", "Amount in euros (v1)"))
        .await
        .unwrap();
    let t_money = ext
        .add_node(Node::new("type", "Money", "Base monetary type"))
        .await
        .unwrap();
    let t_old = ext
        .add_node(Node::new("type", "LegacyType", "To be removed in v2"))
        .await
        .unwrap();
    let rel_sub = ext
        .add_node(Node::new("relation", "subtype_of", "Subtype relation"))
        .await
        .unwrap();
    ext.add_edge(Edge {
        status: EdgeStatus::Confirmed,
        ..Edge::proposed(&t_eur, &rel_sub, &t_money)
    })
    .await
    .unwrap();

    // Target project graph
    let proj = Epistia::builder()
        .sqlite(":memory:")
        .namespace("project")
        .build()
        .await
        .unwrap();
    let income = proj
        .add_node(Node::new("concept", "Gross Income", "Annual gross income").layer("concepts"))
        .await
        .unwrap();
    let rel_has_type = proj
        .add_node(Node::new("relation", "has_type", "Concept has domain type"))
        .await
        .unwrap();

    // Initial import as read-only overlay layer
    let rep1 = proj
        .import_layer_from_store(
            ext.store(),
            "types",
            None,
            "domain-types",
            true,
            Some("types.db#types"),
        )
        .await
        .unwrap();
    assert_eq!(rep1.nodes_upserted, 4); // MoneyEUR, Money, LegacyType, subtype_of
    assert_eq!(rep1.edges_upserted, 1);
    assert_eq!(rep1.nodes_removed, 0);
    assert!(rep1.readonly);

    // Direct edit on imported readonly node is blocked
    assert!(proj
        .update_node(
            &t_eur,
            NodeUpdate {
                body: Some("illegal edit".into()),
                ..Default::default()
            },
        )
        .await
        .is_err());

    // Cross-layer edge from writable "concepts" -> readonly "domain-types" succeeds!
    let cross_edge = proj
        .add_edge(Edge {
            status: EdgeStatus::Confirmed,
            ..Edge::proposed(&income, &rel_has_type, &t_eur).layer("concepts")
        })
        .await
        .unwrap();

    // Mutate external source DB: update MoneyEUR, delete LegacyType, add Percentage
    ext.update_node(
        &t_eur,
        NodeUpdate {
            body: Some("Amount in euros (v2 updated)".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    ext.delete_node(&t_old).await.unwrap();
    let t_pct = ext
        .add_node(Node::new("type", "Percentage", "0..100 ratio"))
        .await
        .unwrap();

    // Re-sync!
    let rep2 = proj
        .import_layer_from_store(
            ext.store(),
            "types",
            None,
            "domain-types",
            true,
            Some("types.db#types"),
        )
        .await
        .unwrap();
    assert_eq!(rep2.nodes_removed, 1); // LegacyType pruned
    assert!(proj.store().get_node("project", &t_old).await.unwrap().is_none());
    assert!(proj.store().get_node("project", &t_pct).await.unwrap().is_some());
    let eur_after = proj
        .store()
        .get_node("project", &t_eur)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(eur_after.body, "Amount in euros (v2 updated)");

    // Cross-layer edge from "concepts" -> MoneyEUR is STILL intact!
    let edge_after = proj
        .store()
        .get_edge("project", &cross_edge)
        .await
        .unwrap()
        .expect("cross-layer edge must survive re-sync");
    assert_eq!(edge_after.src, income);
    assert_eq!(edge_after.dst, t_eur);
    assert_eq!(edge_after.layer, "concepts");
}
