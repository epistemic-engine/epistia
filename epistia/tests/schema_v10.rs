//! Integration tests for Epistia Schema v10:
//! - Phase 4: Reversible `node_alias`, 1-hop flattening, triggers, recall SQL grouping before LIMIT,
//!   mentions/spans preservation, `SELECT DISTINCT` aggregations, and Undo/Redo.
//! - Phase 5: Full bi-temporality (`as_of` x `known_at`), `node_version`, and `edge_history` (added in Phase 5).

use epistia::app::{capture_graph_bundle, redo_last, undo_last, NewAuditEvent};
use epistia::{
    Edge, EdgeFilter, EdgeStatus, Epistia, ExpandOpts, Node, NodeFilter, NodeUpdate, PprOpts,
    RecallOpts, SqliteStore, ValidTimePatch,
};
use serde_json::json;

fn temp_db(name: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("epistia_v10_{name}_{}.db", std::process::id()));
    let _ = std::fs::remove_file(&p);
    let _ = std::fs::remove_file(p.with_extension("db-wal"));
    let _ = std::fs::remove_file(p.with_extension("db-shm"));
    p
}

#[tokio::test]
async fn node_alias_resolves_edges_mentions_recall_distinct_aggs_and_unaliases_losslessly() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("v10_alias")
        .build()
        .await
        .unwrap();

    // Two distinct documents mentioning the same underlying datastore under different local names
    let s1 = c
        .add_source("file:///paper1.md", Some("text/markdown"), "Paper 1: AlphaSys uses Neo4j graph DB.")
        .await
        .unwrap();
    let s2 = c
        .add_source("file:///paper2.md", Some("text/markdown"), "Paper 2: BetaSys relies on Neo4j Database.")
        .await
        .unwrap();

    let alpha = c.add_node(Node::new("entity", "AlphaSys", "System A").source_id(&s1)).await.unwrap();
    let beta = c.add_node(Node::new("entity", "BetaSys", "System B").source_id(&s2)).await.unwrap();
    let neo_canon = c
        .add_node(Node::new("entity", "Neo4j", "Canonical graph database").source_id(&s1))
        .await
        .unwrap();
    let neo_alias = c
        .add_node(Node::new("entity", "Neo4j Database", "Paper 2 local mention of Neo4j").source_id(&s2))
        .await
        .unwrap();
    let rel_uses = c.add_node(Node::new("relation", "uses", "System uses datastore")).await.unwrap();

    c.add_mention(&neo_canon, &s1, 23, 28).await.unwrap();
    c.add_mention(&neo_alias, &s2, 27, 41).await.unwrap();

    let e1 = c
        .add_edge(Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&alpha, &rel_uses, &neo_canon) })
        .await
        .unwrap();
    let e2 = c
        .add_edge(Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&beta, &rel_uses, &neo_alias) })
        .await
        .unwrap();

    // Before aliasing: AlphaSys and BetaSys do NOT share a target yet
    let shared_before = c.store().shared_targets_as_of("v10_alias", Some("uses"), None).await.unwrap();
    assert!(shared_before.is_empty());

    // Add duplicate logical triple via alias (AlphaSys -> neo_alias) to verify SELECT DISTINCT aggregations after aliasing
    let _e_dup = c
        .add_edge(Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&alpha, &rel_uses, &neo_alias) })
        .await
        .unwrap();

    // Record reversible alias: neo_alias -> neo_canon
    let before = capture_graph_bundle(&c, &[neo_canon.clone(), neo_alias.clone()], &[]).await.unwrap();
    c.alias_node(&neo_alias, &neo_canon, Some(&s2), Some(0.96), None)
        .await
        .unwrap();
    let after = capture_graph_bundle(&c, &[neo_canon.clone(), neo_alias.clone()], &[]).await.unwrap();
    assert!(before.aliases.is_empty());
    assert_eq!(after.aliases.len(), 1);

    // 1. Edges & traversal resolve transparently through `node_alias` (both from canonical and alias seeds)
    let sub = c
        .expand(ExpandOpts::from(&[&alpha]).hops(2).bidirectional(true))
        .await
        .unwrap();
    let sub_ids: Vec<&str> = sub.nodes.iter().map(|n| n.id.as_str()).collect();
    assert!(sub_ids.contains(&neo_canon.as_str()));
    assert!(sub_ids.contains(&beta.as_str()), "BetaSys must be reachable via aliased Neo4j bridge");
    assert!(!sub_ids.contains(&neo_alias.as_str()), "alias node must resolve to canonical node");
    assert!(c.has_active_edge(&beta, "uses", &neo_canon).await.unwrap());
    assert!(c.has_active_edge(&beta, "uses", &neo_alias).await.unwrap());

    // 2. Mentions & source spans preserve citations from BOTH canonical and aliased nodes!
    let mentions = c.store().mentions_for_nodes(std::slice::from_ref(&neo_canon)).await.unwrap();
    assert_eq!(mentions.get(&neo_canon).map(Vec::len), Some(2));
    let spans = c.store().source_spans_for_nodes("v10_alias", std::slice::from_ref(&neo_canon), 20).await.unwrap();
    assert_eq!(spans.len(), 2, "must include source spans from both Paper 1 and Paper 2");

    // 3. Shared targets & relation counts deduplicate resolved `(src, rel, dst)` triples
    let shared = c.store().shared_targets_as_of("v10_alias", Some("uses"), None).await.unwrap();
    assert_eq!(shared.len(), 1);
    assert_eq!(shared[0].target_id, neo_canon);
    assert_eq!(shared[0].sources.len(), 2);
    let rcounts = c.store().relation_counts_as_of("v10_alias", Some("uses"), None).await.unwrap();
    assert_eq!(rcounts.len(), 1);
    assert_eq!(rcounts[0].edge_count, 2, "AlphaSys->neo_canon and AlphaSys->neo_alias must deduplicate to 1 logical triple");

    // 4. query_nodes hides aliases by default, shows them with `include_aliases(true)`
    let default_nodes = c.query_nodes(&NodeFilter::new()).await.unwrap();
    assert_eq!(default_nodes.len(), 3, "AlphaSys, BetaSys, Neo4j (neo_alias excluded)");
    let all_nodes = c.query_nodes(&NodeFilter::new().include_aliases(true)).await.unwrap();
    assert_eq!(all_nodes.len(), 4);

    // 5. Recall groups by canonical_id BEFORE LIMIT so `LIMIT 2` returns 2 distinct canonical nodes
    let extra = c.add_node(Node::new("entity", "Neo4jAura", "Cloud Neo4j service")).await.unwrap();
    let hits = c.recall("Neo4j", RecallOpts::text_only(2)).await.unwrap();
    assert_eq!(hits.len(), 2, "LIMIT 2 must not shrink when alias & canonical both match");
    let hit_ids: Vec<&str> = hits.iter().map(|h| h.id.as_str()).collect();
    assert!(hit_ids.contains(&neo_canon.as_str()));
    assert!(hit_ids.contains(&extra.as_str()));
    assert!(!hit_ids.contains(&neo_alias.as_str()));

    // 6. Undo/Redo reverses and replays `node_alias` atomically!
    let app = c.app_store().unwrap();
    app.record_audit_event(
        "v10_alias",
        NewAuditEvent {
            scope: "test".into(),
            actor: "agent".into(),
            origin: "manual".into(),
            action: "alias_node".into(),
            summary: "Alias Neo4j Database -> Neo4j".into(),
            target_ids: vec![neo_alias.clone(), neo_canon.clone()],
            meta_json: json!({}),
            before,
            after,
            undoable: true,
            linked_event_id: None,
        },
    )
    .await
    .unwrap();

    undo_last(&c, "agent").await.unwrap().expect("undo alias");
    assert!(c.list_node_aliases(None).await.unwrap().is_empty());
    assert!(!c.has_active_edge(&beta, "uses", &neo_canon).await.unwrap());
    assert!(c.has_active_edge(&beta, "uses", &neo_alias).await.unwrap());

    redo_last(&c, "agent").await.unwrap().expect("redo alias");
    assert_eq!(c.list_node_aliases(None).await.unwrap().len(), 1);
    assert!(c.has_active_edge(&beta, "uses", &neo_canon).await.unwrap());

    // 7. Explicit unalias_node restores original separated subgraphs with ZERO data loss
    assert!(c.unalias_node(&neo_alias).await.unwrap());
    let e1_row = c.store().get_edge("v10_alias", &e1).await.unwrap().unwrap();
    let e2_row = c.store().get_edge("v10_alias", &e2).await.unwrap().unwrap();
    assert_eq!(e1_row.dst, neo_canon);
    assert_eq!(e2_row.dst, neo_alias, "raw edge was never rewritten");
    let m_after = c.store().mentions_for_nodes(&[neo_canon.clone(), neo_alias.clone()]).await.unwrap();
    assert_eq!(m_after.get(&neo_canon).map(Vec::len), Some(1));
    assert_eq!(m_after.get(&neo_alias).map(Vec::len), Some(1));
}

#[tokio::test]
async fn node_alias_triggers_enforce_1hop_flattening_and_reject_invalid_links() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("ns1")
        .build()
        .await
        .unwrap();

    let a = c.add_node(Node::new("entity", "NodeA", "")).await.unwrap();
    let b = c.add_node(Node::new("entity", "NodeB", "")).await.unwrap();
    let d = c.add_node(Node::new("entity", "NodeD", "")).await.unwrap();
    let deleted = c.add_node(Node::new("entity", "Deleted", "")).await.unwrap();
    let rel = c.add_node(Node::new("relation", "uses", "")).await.unwrap();
    let foreign = c.store().add_node("ns2", Node::new("entity", "Foreign", "")).await.unwrap();

    c.store().soft_delete_node("ns1", &deleted).await.unwrap();

    // Self-alias, relation-node, cross-namespace, and soft-deleted links are all rejected
    assert!(c.alias_node(&a, &a, None, None, None).await.is_err());
    assert!(c.alias_node(&rel, &a, None, None, None).await.is_err());
    assert!(c.alias_node(&a, &rel, None, None, None).await.is_err());
    assert!(c.alias_node(&a, &foreign, None, None, None).await.is_err());
    assert!(c.alias_node(&deleted, &a, None, None, None).await.is_err());
    assert!(c.alias_node(&a, &deleted, None, None, None).await.is_err());

    // 1-hop flattening: A -> B, then B -> D atomically flattens A -> D!
    c.alias_node(&a, &b, None, None, None).await.unwrap();
    c.alias_node(&b, &d, None, None, None).await.unwrap();
    assert_eq!(c.resolve_canonical_node_id(&a).await.unwrap(), d);
    assert_eq!(c.resolve_canonical_node_id(&b).await.unwrap(), d);

    // Pointing a new alias to an existing alias (A) is rejected (1-hop invariant)
    let x = c.add_node(Node::new("entity", "NodeX", "")).await.unwrap();
    assert!(c.alias_node(&x, &a, None, None, None).await.is_err());
}

#[tokio::test]
async fn v9_to_v10_full_migration_backfills_tentative_tx_times_and_multilingual_fts() {
    let path = temp_db("migrate_v9_to_v10");

    let (e_judged, e_unjudged, e_superseded, deleted_id) = {
        let store = SqliteStore::open(&path).unwrap();
        let n_dutch = store
            .add_node(
                "legal",
                Node::new(
                    "concept",
                    "Belastingplichtige",
                    "Een coöperatie met éénmalig voordeel voor de belastingplichtige.",
                ),
            )
            .unwrap();
        let n_target_legal = store
            .add_node("legal", Node::new("concept", "Aangifte", "Jaarlijkse aangifte"))
            .unwrap();
        let n_deleted = store
            .add_node(
                "legal",
                Node::new("concept", "VerwijderdBegrip", "Uniekwoord spookterm belastingplichtige"),
            )
            .unwrap();
        store.soft_delete_node("legal", &n_deleted).unwrap();
        let rel = store
            .add_node("legal", Node::new("relation", "dient_in", "dient in"))
            .unwrap();
        let e_judged = store
            .add_edge("legal", Edge::proposed(&n_dutch, &rel, &n_target_legal))
            .unwrap();
        let e_unjudged = store
            .add_edge("legal", Edge::proposed(&n_target_legal, &rel, &n_dutch))
            .unwrap();
        let e_superseded = store
            .add_edge("legal", Edge::proposed(&n_dutch, &rel, &n_target_legal))
            .unwrap();

        // Simulate pre-v10 v9 state directly via SQL:
        let conn = store.conn();
        conn.execute_batch(
            "DROP VIEW IF EXISTS edge_traversable;
             DROP VIEW IF EXISTS edge_resolved;
             DROP TRIGGER IF EXISTS node_alias_check_ins;
             DROP TRIGGER IF EXISTS node_alias_check_upd;
             DROP TABLE IF EXISTS node_alias;
             DROP TABLE IF EXISTS node_version;
             DROP TABLE IF EXISTS edge_history;
             DROP INDEX IF EXISTS node_validity;
             DROP INDEX IF EXISTS edge_tx_time;
             ALTER TABLE node DROP COLUMN valid_from;
             ALTER TABLE node DROP COLUMN valid_until;
             ALTER TABLE edge DROP COLUMN props;
             ALTER TABLE edge DROP COLUMN judged_at;
             ALTER TABLE edge DROP COLUMN superseded_at;
             DROP TRIGGER IF EXISTS node_fts_ins;
             DROP TRIGGER IF EXISTS node_fts_del;
             DROP TRIGGER IF EXISTS node_fts_upd_active;
             DROP TRIGGER IF EXISTS node_fts_upd_soft_del;
             DROP TRIGGER IF EXISTS node_fts_upd_restore;
             DROP TABLE IF EXISTS node_fts;
             CREATE VIRTUAL TABLE node_fts USING fts5(
               label, body,
               content='node', content_rowid='rowid',
               tokenize='porter unicode61'
             );
             INSERT INTO node_fts(rowid, label, body)
               SELECT rowid, label, body FROM node WHERE deleted_at IS NULL;
             UPDATE meta SET value = '9' WHERE key = 'schema_version';",
        )
        .unwrap();
        conn.execute(
            "UPDATE edge SET judge_p = 0.58, status = 'proposed' WHERE id = ?1",
            [&e_judged],
        )
        .unwrap();
        conn.execute(
            "UPDATE edge SET status = 'superseded',
             evidence = '{\"superseded\":{\"at\":\"2025-05-01T12:00:00.000Z\",\"reason\":\"updated\"}}'
             WHERE id = ?1",
            [&e_superseded],
        )
        .unwrap();
        (e_judged, e_unjudged, e_superseded, n_deleted)
    };

    // Reopen via Epistia -> runs migrate_v10 cleanly
    let c = Epistia::builder()
        .sqlite(&path)
        .namespace("legal")
        .build()
        .await
        .unwrap();

    let meta = c.store().meta_all().await.unwrap();
    assert_eq!(meta.get("schema_version").map(String::as_str), Some("10"));

    // Judged proposed edge became `tentative`, unjudged stayed `proposed`
    assert_eq!(
        c.store().get_edge("legal", &e_judged).await.unwrap().unwrap().status,
        "tentative"
    );
    assert_eq!(
        c.store().get_edge("legal", &e_unjudged).await.unwrap().unwrap().status,
        "proposed"
    );

    // Backfilled `superseded_at` and `judged_at` in edge_history head
    let sup_hist = c.edge_history(&e_superseded).await.unwrap();
    assert_eq!(sup_hist.len(), 1);
    assert_eq!(
        sup_hist[0].superseded_at.as_deref(),
        Some("2025-05-01T12:00:00.000Z")
    );
    let jud_hist = c.edge_history(&e_judged).await.unwrap();
    assert_eq!(jud_hist.len(), 1);
    assert!(jud_hist[0].judged_at.is_some());

    // Multilingual FTS5 (unicode61 remove_diacritics 2): matches Dutch & diacritic-folded terms
    let hits_coop = c.recall("cooperatie", RecallOpts::text_only(10)).await.unwrap();
    assert_eq!(hits_coop.len(), 1);
    assert_eq!(hits_coop[0].label, "Belastingplichtige");

    let hits_een = c.recall("eenmalig", RecallOpts::text_only(10)).await.unwrap();
    assert_eq!(hits_een.len(), 1);

    // Soft-deleted node MUST remain invisible in FTS5 after migration
    let hits_ghost = c.recall("spookterm", RecallOpts::text_only(10)).await.unwrap();
    assert!(hits_ghost.is_empty());
    let hits_all = c.recall("belastingplichtige", RecallOpts::text_only(10)).await.unwrap();
    assert!(hits_all.iter().all(|h| h.id != deleted_id));
}

#[tokio::test]
async fn bitemporal_as_of_vs_known_at_nodes_edges_aliases_and_append_only_undo_redo() {
    let path = temp_db("bitemporal_v10");
    let c = Epistia::builder()
        .sqlite(&path)
        .namespace("bt")
        .build()
        .await
        .unwrap();

    // 1. Create initial nodes (valid from 2024-01-01) and a confirmed edge active in 2024.
    let alice = c
        .add_node(
            Node::new("entity", "Alice", "Alice is an engineer on Team Core.")
                .slug("alice")
                .valid_from("2024-01-01"),
        )
        .await
        .unwrap();
    let team_a = c
        .add_node(Node::new("entity", "Team Core", "Core platform team."))
        .await
        .unwrap();
    let team_b = c
        .add_node(Node::new("entity", "Team AI", "Applied AI team."))
        .await
        .unwrap();
    let alias_team_b = c
        .add_node(Node::new("entity", "AI Division", "Alternate document name for Team AI."))
        .await
        .unwrap();
    let temp_node = c
        .add_node(
            Node::new("entity", "LegacyBox", "Legacy server active before retirement.")
                .valid_from("2024-01-01")
                .valid_until("2025-01-01"),
        )
        .await
        .unwrap();
    let rel = c.relation("works_on", "The person works on the team.").await.unwrap();

    let e_core = c
        .add_edge(Edge::proposed(&alice, &rel, &team_a).valid_from("2024-01-01"))
        .await
        .unwrap();
    c.store()
        .set_edge_judgement("bt", &e_core, 0.94, "confirmed")
        .await
        .unwrap();

    // Capture T1 strictly AFTER initial state (so everything above has tx_from <= T1).
    let t1 = {
        let hist = c.edge_history(&e_core).await.unwrap();
        let last_edge_tx = hist.last().unwrap().tx_from.clone();
        epistia::next_monotonic_utc(&last_edge_tx)
    };
    // Sleep 5ms so all subsequent mutations have real wall-clock timestamps > T1.
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;

    // 2. Mutations AFTER T1:
    // (a) Retroactive edge inserted AFTER T1, claiming real-world validity starting 2024-01-01
    let e_retro = c
        .add_edge(
            Edge::proposed(&alice, &rel, &alias_team_b)
                .valid_from("2024-01-01")
                .props(json!({ "retroactive": true })),
        )
        .await
        .unwrap();
    c.store()
        .set_edge_judgement("bt", &e_retro, 0.91, "confirmed")
        .await
        .unwrap();

    // (b) Supersede `e_core` AFTER T1 (closing valid_until at 2024-09-01 via replacement edge)
    let e_new_core = c
        .add_edge(Edge::proposed(&alice, &rel, &team_b).valid_from("2024-09-01"))
        .await
        .unwrap();
    c.store()
        .supersede_edge("bt", &e_core, &e_new_core, Some("reorg"))
        .await
        .unwrap();

    // (c) Edit Alice's body + valid_until AFTER T1 (recorded as an undoable audit event)
    let before_bundle = capture_graph_bundle(&c, std::slice::from_ref(&alice), &[])
        .await
        .unwrap();
    c.update_node(
        &alice,
        NodeUpdate {
            body: Some("Alice is now Staff Engineer on Team AI.".into()),
            valid_until: ValidTimePatch::Set("2026-12-31".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let after_bundle = capture_graph_bundle(&c, std::slice::from_ref(&alice), &[])
        .await
        .unwrap();
    let app = c.app().unwrap();
    app.record_audit_event(NewAuditEvent {
        scope: "v10-bt".into(),
        actor: "test".into(),
        origin: "manual".into(),
        action: "edit_alice".into(),
        summary: "Update Alice role".into(),
        target_ids: vec![alice.clone()],
        meta_json: json!({}),
        before: before_bundle,
        after: after_bundle,
        undoable: true,
        linked_event_id: None,
    })
    .await
    .unwrap();

    // (d) Soft-delete `temp_node` AFTER T1
    assert!(c.soft_delete_node(&temp_node).await.unwrap());

    // (e) Alias `alias_team_b -> team_b` AFTER T1 (Correction #6: must NOT apply at known_at = T1!)
    c.alias_node(&alias_team_b, &team_b, None, Some(0.96), None)
        .await
        .unwrap();

    // ── ASSERTION A: `as_of = "2024-06-01", known_at = None` (what do we know NOW was true in June 2024?)
    let sub_now_june = c
        .expand(
            ExpandOpts::from(&[&alice])
                .hops(1)
                .strict_confirmed(true)
                .as_of("2024-06-01"),
        )
        .await
        .unwrap();
    let now_june_edge_ids: Vec<&str> = sub_now_june.edges.iter().map(|e| e.id.as_str()).collect();
    assert!(now_june_edge_ids.contains(&e_core.as_str()));
    assert!(now_june_edge_ids.contains(&e_retro.as_str()));
    let retro_now = sub_now_june.edges.iter().find(|e| e.id == e_retro).unwrap();
    assert_eq!(retro_now.dst, team_b);

    // ── ASSERTION B: `as_of = "2024-06-01", known_at = T1` (what did we know AT T1 about June 2024?)
    let sub_t1_june = c
        .expand(
            ExpandOpts::from(&[&alice])
                .hops(1)
                .strict_confirmed(true)
                .as_of("2024-06-01")
                .known_at(&t1),
        )
        .await
        .unwrap();
    let t1_june_edge_ids: Vec<&str> = sub_t1_june.edges.iter().map(|e| e.id.as_str()).collect();
    assert_eq!(t1_june_edge_ids, vec![e_core.as_str()]);
    assert_eq!(sub_t1_june.edges[0].status, "confirmed");

    // Verify `query_edges` and `ppr` honor `known_at = T1` identically
    let qe_t1 = c
        .query_edges(&EdgeFilter::new().src(&alice).as_of("2024-06-01").known_at(&t1))
        .await
        .unwrap();
    assert_eq!(qe_t1.len(), 1);
    assert_eq!(qe_t1[0].id, e_core);
    assert_eq!(qe_t1[0].status, "confirmed");

    let ppr_t1 = c
        .ppr(
            PprOpts::from(&[&alice])
                .strict_confirmed(true)
                .as_of("2024-06-01")
                .known_at(&t1),
        )
        .await
        .unwrap();
    assert!(ppr_t1.subgraph.edges.iter().all(|e| e.id == e_core));

    // ── ASSERTION C: Node version reconstruction at `known_at = T1` vs `known_at = None`
    let alice_at_t1 = c
        .get_node_at(&alice, Some("2024-06-01"), Some(&t1))
        .await
        .unwrap()
        .expect("Alice existed at T1");
    assert_eq!(alice_at_t1.body, "Alice is an engineer on Team Core.");
    assert_eq!(alice_at_t1.valid_until, None);

    let alice_now = c
        .get_node_at(&alice, Some("2024-06-01"), None)
        .await
        .unwrap()
        .expect("Alice valid in June 2024");
    assert_eq!(alice_now.body, "Alice is now Staff Engineer on Team AI.");
    assert_eq!(
        alice_now.valid_until.as_deref(),
        Some("2026-12-31T00:00:00.000Z")
    );
    assert!(c
        .get_node_at(&alice, Some("2027-06-01"), None)
        .await
        .unwrap()
        .is_none());

    // Soft-deleted `temp_node` is INVISIBLE now, but STILL VISIBLE at `known_at = T1` (get_node_at + recall!)
    assert!(c
        .get_node_at(&temp_node, Some("2024-06-01"), None)
        .await
        .unwrap()
        .is_none());
    let temp_at_t1 = c
        .get_node_at(&temp_node, Some("2024-06-01"), Some(&t1))
        .await
        .unwrap()
        .expect("LegacyBox was still active at T1");
    assert_eq!(temp_at_t1.label, "LegacyBox");

    let recall_now_legacy = c
        .recall("LegacyBox", RecallOpts::text_only(10))
        .await
        .unwrap();
    assert!(recall_now_legacy.is_empty());

    let recall_t1_legacy = c
        .recall(
            "LegacyBox",
            RecallOpts::text_only(10).as_of("2024-06-01").known_at(&t1),
        )
        .await
        .unwrap();
    assert_eq!(recall_t1_legacy.len(), 1);
    assert_eq!(recall_t1_legacy[0].id, temp_node);

    // ── ASSERTION D (Correction #6): `node_alias` created after T1 does NOT collapse `alias_team_b` at T1!
    let qn_now = c.query_nodes(&NodeFilter::new()).await.unwrap();
    assert!(qn_now
        .iter()
        .all(|n| n.id.as_deref() != Some(alias_team_b.as_str())));

    let qn_t1 = c
        .query_nodes(&NodeFilter::new().known_at(&t1))
        .await
        .unwrap();
    assert!(qn_t1
        .iter()
        .any(|n| n.id.as_deref() == Some(alias_team_b.as_str())));
    assert!(qn_t1
        .iter()
        .any(|n| n.id.as_deref() == Some(temp_node.as_str())));

    // ── ASSERTION E (Correction #4): Undo/Redo restores `valid_from`/`valid_until` AND keeps `node_version` strictly append-only!
    let hist_before_undo = c.node_history(&alice).await.unwrap();
    assert_eq!(hist_before_undo.len(), 2);
    assert!(hist_before_undo[0].tx_until.is_some());
    assert!(hist_before_undo[1].tx_until.is_none());

    undo_last(&c, "test").await.unwrap().unwrap();
    let alice_undone = c.store().get_node("bt", &alice).await.unwrap().unwrap();
    assert_eq!(alice_undone.body, "Alice is an engineer on Team Core.");
    assert_eq!(alice_undone.valid_until, None);
    let hist_after_undo = c.node_history(&alice).await.unwrap();
    assert_eq!(hist_after_undo.len(), 3);
    assert!(hist_after_undo[0].tx_from < hist_after_undo[1].tx_from);
    assert!(hist_after_undo[1].tx_from < hist_after_undo[2].tx_from);

    redo_last(&c, "test").await.unwrap().unwrap();
    let alice_redone = c.store().get_node("bt", &alice).await.unwrap().unwrap();
    assert_eq!(alice_redone.body, "Alice is now Staff Engineer on Team AI.");
    assert_eq!(
        alice_redone.valid_until.as_deref(),
        Some("2026-12-31T00:00:00.000Z")
    );
    let hist_after_redo = c.node_history(&alice).await.unwrap();
    assert_eq!(hist_after_redo.len(), 4);
}

#[tokio::test]
async fn soft_delete_canonical_cleans_node_alias_keeps_alias_peer_visible_and_redo_succeeds() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("v10_del_alias")
        .build()
        .await
        .unwrap();

    let canon = c
        .add_node(Node::new("entity", "Neo4j", "Canonical node"))
        .await
        .unwrap();
    let peer = c
        .add_node(Node::new("entity", "Neo4j Database", "Document B peer node"))
        .await
        .unwrap();
    c.alias_node(&peer, &canon, None, Some(0.95), None)
        .await
        .unwrap();

    // Soft-delete `canon` inside an audited action
    let before = capture_graph_bundle(&c, std::slice::from_ref(&canon), &[])
        .await
        .unwrap();
    assert_eq!(before.aliases.len(), 1);
    assert!(c.soft_delete_node(&canon).await.unwrap());
    let after = capture_graph_bundle(&c, std::slice::from_ref(&canon), &[])
        .await
        .unwrap();
    assert!(
        after.aliases.is_empty(),
        "soft_delete_node must clean up dangling node_alias links"
    );

    // `peer` must NOT vanish from query_nodes or recall now that `canon` is soft-deleted!
    let active = c.query_nodes(&NodeFilter::new()).await.unwrap();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].id.as_deref(), Some(peer.as_str()));
    let hits = c.recall("Neo4j", RecallOpts::text_only(10)).await.unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, peer);

    // Record audit event and verify BOTH undo_last AND redo_last succeed cleanly without trigger crash
    let app = c.app().unwrap();
    app.record_audit_event(NewAuditEvent {
        scope: "v10-del".into(),
        actor: "agent".into(),
        origin: "manual".into(),
        action: "soft_delete_canonical".into(),
        summary: "Soft-delete Neo4j".into(),
        target_ids: vec![canon.clone()],
        meta_json: json!({}),
        before,
        after,
        undoable: true,
        linked_event_id: None,
    })
    .await
    .unwrap();

    undo_last(&c, "agent").await.unwrap().expect("undo soft-delete");
    assert_eq!(c.list_node_aliases(None).await.unwrap().len(), 1);
    let active_undone = c.query_nodes(&NodeFilter::new()).await.unwrap();
    assert_eq!(active_undone.len(), 1);
    assert_eq!(active_undone[0].id.as_deref(), Some(canon.as_str()));

    redo_last(&c, "agent").await.unwrap().expect("redo soft-delete must not crash");
    assert!(c.list_node_aliases(None).await.unwrap().is_empty());
    let active_redone = c.query_nodes(&NodeFilter::new()).await.unwrap();
    assert_eq!(active_redone.len(), 1);
    assert_eq!(active_redone[0].id.as_deref(), Some(peer.as_str()));
}

#[tokio::test]
async fn active_expand_and_ppr_enforce_node_validity_windows_without_known_at() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("v10_node_valid")
        .build()
        .await
        .unwrap();

    let hub = c
        .add_node(Node::new("entity", "Alice", "Active engineer"))
        .await
        .unwrap();
    let expired_srv = c
        .add_node(
            Node::new("entity", "LegacyBox", "Retired in 2025")
                .valid_from("2024-01-01")
                .valid_until("2025-01-01"),
        )
        .await
        .unwrap();
    let current_srv = c
        .add_node(
            Node::new("entity", "ProdBox", "Commissioned in 2025")
                .valid_from("2025-01-01"),
        )
        .await
        .unwrap();
    let rel = c.relation("manages", "Manages server").await.unwrap();

    // Timeless confirmed edges; temporal window lives on the endpoint nodes themselves!
    let mut e1 = Edge::proposed(&hub, &rel, &expired_srv);
    e1.status = EdgeStatus::Confirmed;
    c.add_edge(e1).await.unwrap();

    let mut e2 = Edge::proposed(&hub, &rel, &current_srv);
    e2.status = EdgeStatus::Confirmed;
    c.add_edge(e2).await.unwrap();

    // In 2024 (`known_at = None`, pure SQL `walk_sql` & `ppr_rank`): only LegacyBox is valid
    let sub_2024 = c
        .expand(ExpandOpts::from(&[&hub]).hops(1).as_of("2024-06-01"))
        .await
        .unwrap();
    let ids_2024: Vec<&str> = sub_2024.nodes.iter().map(|n| n.id.as_str()).collect();
    assert!(ids_2024.contains(&expired_srv.as_str()));
    assert!(!ids_2024.contains(&current_srv.as_str()));

    let ppr_2024 = c
        .ppr(PprOpts::from(&[&hub]).as_of("2024-06-01"))
        .await
        .unwrap();
    let ppr_ids_2024: Vec<&str> = ppr_2024.subgraph.nodes.iter().map(|n| n.id.as_str()).collect();
    assert!(ppr_ids_2024.contains(&expired_srv.as_str()));
    assert!(!ppr_ids_2024.contains(&current_srv.as_str()));

    // At `now` (and in 2026) without `include_expired`: LegacyBox is excluded, ProdBox is included
    let sub_now = c.expand(ExpandOpts::from(&[&hub]).hops(1)).await.unwrap();
    let ids_now: Vec<&str> = sub_now.nodes.iter().map(|n| n.id.as_str()).collect();
    assert!(!ids_now.contains(&expired_srv.as_str()));
    assert!(ids_now.contains(&current_srv.as_str()));

    let ppr_now = c.ppr(PprOpts::from(&[&hub])).await.unwrap();
    let ppr_ids_now: Vec<&str> = ppr_now.subgraph.nodes.iter().map(|n| n.id.as_str()).collect();
    assert!(!ppr_ids_now.contains(&expired_srv.as_str()));
    assert!(ppr_ids_now.contains(&current_srv.as_str()));

    // With `include_expired(true)`: both nodes are traversed
    let sub_all = c
        .expand(ExpandOpts::from(&[&hub]).hops(1).include_expired(true))
        .await
        .unwrap();
    let ids_all: Vec<&str> = sub_all.nodes.iter().map(|n| n.id.as_str()).collect();
    assert!(ids_all.contains(&expired_srv.as_str()));
    assert!(ids_all.contains(&current_srv.as_str()));
}

#[tokio::test]
async fn legacy_v1_database_migrates_atomically_through_all_versions_to_v10() {
    let db_path = temp_db("legacy_v1_to_v10");
    let raw_schema = include_str!("../src/store/schema.sql");
    // Strip the lazy `node_vec` block just like v1 did.
    let start = raw_schema.find("CREATE VIRTUAL TABLE node_vec").unwrap();
    let end = raw_schema[start..].find("\n);").unwrap() + start + 3;
    let v1_ddl = format!("{}{}", &raw_schema[..start], &raw_schema[end..]);

    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute_batch(&v1_ddl).unwrap();
        conn.execute(
            "INSERT INTO meta(key, value) VALUES ('schema_version', '1')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO node(id, namespace, kind, label, body) VALUES ('n1', 'v1ns', 'entity', 'LegacyNode', 'Created on schema v1')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO node(id, namespace, kind, label, body) VALUES ('n2', 'v1ns', 'entity', 'TargetNode', 'Also on schema v1')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO node(id, namespace, kind, label, body) VALUES ('r1', 'v1ns', 'relation', 'links_to', 'Generic link')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO edge(id, namespace, src, dst, rel_id, status, judge_p)
             VALUES ('e1', 'v1ns', 'n1', 'n2', 'r1', 'proposed', 0.61)",
            [],
        )
        .unwrap();
    }

    let c = Epistia::builder()
        .sqlite(&db_path)
        .namespace("v1ns")
        .build()
        .await
        .unwrap();
    let e1 = c.store().get_edge("v1ns", "e1").await.unwrap().unwrap();
    assert_eq!(e1.status, "tentative", "judged v1 proposed edge must backfill to tentative");
    let hits = c.recall("LegacyNode", RecallOpts::text_only(5)).await.unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, "n1");
    let _ = std::fs::remove_file(&db_path);
}

#[test]
fn migration_failure_rolls_back_atomically_without_half_migrated_state() {
    let db_path = temp_db("atomic_rollback_v9_v10");
    // Build a clean v10 DB, roll it back to v9 shape (no node_alias, no node_version, no edge_history),
    // and plant a trigger that aborts when meta.schema_version is updated to '10'.
    {
        let s = SqliteStore::open(&db_path).unwrap();
        let conn = s.conn();
        conn.execute_batch(
            "DROP VIEW IF EXISTS edge_traversable;
             DROP VIEW IF EXISTS edge_resolved;
             DROP TABLE IF EXISTS node_alias;
             DROP TABLE IF EXISTS node_version;
             DROP TABLE IF EXISTS edge_history;
             INSERT INTO node(id, namespace, kind, label, body) VALUES ('a', 'rb', 'entity', 'A', 'Node A');
             INSERT INTO node(id, namespace, kind, label, body) VALUES ('b', 'rb', 'entity', 'B', 'Node B');
             INSERT INTO node(id, namespace, kind, label, body) VALUES ('r', 'rb', 'relation', 'uses', 'Uses');
             INSERT INTO edge(id, namespace, src, dst, rel_id, status, judge_p)
               VALUES ('e_rb', 'rb', 'a', 'b', 'r', 'proposed', 0.62);
             UPDATE meta SET value = '9' WHERE key = 'schema_version';
             CREATE TRIGGER fail_v10_commit BEFORE UPDATE ON meta
             WHEN NEW.key = 'schema_version' AND NEW.value = '10'
             BEGIN
               SELECT RAISE(ABORT, 'simulated mid-migration failure');
             END;",
        )
        .unwrap();
    }

    // Reopening must fail with our simulated error...
    let err = SqliteStore::open(&db_path).err().expect("migration must fail");
    assert!(
        err.to_string().contains("simulated mid-migration failure"),
        "unexpected error: {err}"
    );

    // ...and the ENTIRE v10 transaction must have rolled back cleanly!
    let conn = rusqlite::Connection::open(&db_path).unwrap();
    let ver: String = conn
        .query_row("SELECT value FROM meta WHERE key = 'schema_version'", [], |r| r.get(0))
        .unwrap();
    assert_eq!(ver, "9");
    let status: String = conn
        .query_row("SELECT status FROM edge WHERE id = 'e_rb'", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        status, "proposed",
        "Phase 1 status backfill must have rolled back atomically"
    );
    let alias_tbl: i64 = conn
        .query_row(
            "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'node_alias'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(
        alias_tbl, 0,
        "Phase 4 node_alias DDL must have rolled back atomically"
    );
    let _ = std::fs::remove_file(&db_path);
}
