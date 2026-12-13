//! Schema v8: structured `node.props` JSON metadata, zero-reembed `update_node`,
//! parameterized `query_nodes`/`count_nodes` (including SQLite boolean binding,
//! `kinds` + `layers`, peildatum bounds, pagination > 500), v7→v8 migration,
//! layer import preservation, and `embed_text` UTF-8 length capping.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use epistia::{
    embed::embed_text, Epistia, Embedder, Node, NodeFilter, NodeOrder, NodeUpdate, PropFilter,
    PropsPatch, RecallOpts, Result, SqliteStore, DEFAULT_MAX_EMBED_CHARS,
};
use serde_json::json;

struct SpyEmbedder {
    calls: Arc<AtomicUsize>,
    seen: Arc<Mutex<Vec<String>>>,
}

impl SpyEmbedder {
    fn new() -> (Self, Arc<AtomicUsize>, Arc<Mutex<Vec<String>>>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                calls: Arc::clone(&calls),
                seen: Arc::clone(&seen),
            },
            calls,
            seen,
        )
    }
}

#[async_trait]
impl Embedder for SpyEmbedder {
    fn model(&self) -> &str {
        "spy-test"
    }
    fn dim(&self) -> usize {
        4
    }
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen.lock().unwrap().extend(texts.iter().cloned());
        Ok(texts.iter().map(|_| vec![1.0, 0.0, 0.0, 0.0]).collect())
    }
}

#[tokio::test]
async fn props_crud_validation_and_fts_isolation() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("demo")
        .build()
        .await
        .unwrap();

    let props = json!({
        "bwb_id": "BWBR0005537",
        "artikel_nr": "2.14",
        "archived": false,
        "secret_meta_token": "xyzzy_only_in_props_999",
        "nested": { "rows": [1, 2, 3], "tags": ["a", "b"] }
    });

    let id = c
        .add_node(
            Node::new("article", "Artikel 2.14", "Schone letterlijke wettekst.")
                .slug("art-2-14")
                .props(props.clone()),
        )
        .await
        .unwrap();

    let loaded = c.store().get_node("demo", &id).await.unwrap().unwrap();
    assert_eq!(loaded.props, Some(props));
    assert_eq!(loaded.body, "Schone letterlijke wettekst.");

    // `props` must stay strictly outside FTS5
    let meta_hits = c
        .recall("xyzzy_only_in_props_999", RecallOpts::text_only(10))
        .await
        .unwrap();
    assert!(meta_hits.is_empty(), "props leaked into FTS5 recall");

    let body_hits = c
        .recall("letterlijke wettekst", RecallOpts::text_only(10))
        .await
        .unwrap();
    assert_eq!(body_hits.len(), 1);
    assert_eq!(body_hits[0].id, id);

    // Non-object JSON values must be rejected cleanly
    assert!(c
        .add_node(Node::new("article", "Bad Array", "body").props(json!([1, 2, 3])))
        .await
        .is_err());
    assert!(c
        .add_node(Node::new("article", "Bad String", "body").props(json!("not-an-object")))
        .await
        .is_err());
    assert!(c
        .update_node(&id, NodeUpdate::merge_props(json!(["bad"])))
        .await
        .is_err());
    assert!(c
        .update_node(&id, NodeUpdate::replace_props(Some(json!(42))))
        .await
        .is_err());
}

#[tokio::test]
async fn update_node_zero_reembed_for_props_slug_kind_and_noop_text() {
    let (emb, calls, seen) = SpyEmbedder::new();
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("demo")
        .embedder(emb)
        .build()
        .await
        .unwrap();

    let id = c
        .add_node(
            Node::new("domain_concept", "Belastingplichtige", "Een natuurlijk persoon of rechtspersoon.")
                .props(json!({
                    "review_status": "proposed",
                    "category": "object_type",
                    "only_in_props": "never_embedded_token"
                })),
        )
        .await
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(
        !seen.lock().unwrap()[0].contains("never_embedded_token"),
        "props must never be included in embed_text"
    );

    // 1. Merge patch props -> 0 embed calls
    c.update_node(
        &id,
        NodeUpdate::merge_props(json!({
            "review_status": "confirmed",
            "reviewed_by": "alice",
            "category": null
        })),
    )
    .await
    .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let n = c.store().get_node("demo", &id).await.unwrap().unwrap();
    assert_eq!(
        n.props,
        Some(json!({
            "review_status": "confirmed",
            "reviewed_by": "alice",
            "only_in_props": "never_embedded_token"
        }))
    );

    // 2. Replace props -> 0 embed calls
    c.update_node(
        &id,
        NodeUpdate::replace_props(Some(json!({ "review_status": "archived" }))),
    )
    .await
    .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let n = c.store().get_node("demo", &id).await.unwrap().unwrap();
    assert_eq!(n.props, Some(json!({ "review_status": "archived" })));

    // 3. Clear props -> 0 embed calls
    c.update_node(&id, NodeUpdate::replace_props(None))
        .await
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let n = c.store().get_node("demo", &id).await.unwrap().unwrap();
    assert_eq!(n.props, None);

    // 4. Merge into NULL props starts cleanly from `{}` -> 0 embed calls
    c.update_node(&id, NodeUpdate::merge_props(json!({ "fresh": true })))
        .await
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let n = c.store().get_node("demo", &id).await.unwrap().unwrap();
    assert_eq!(n.props, Some(json!({ "fresh": true })));

    // 5. Updating slug/kind OR passing identical label/body -> 0 embed calls
    c.update_node(
        &id,
        NodeUpdate {
            label: Some("Belastingplichtige".into()),
            body: Some("Een natuurlijk persoon of rechtspersoon.".into()),
            slug: epistia::SlugPatch::Set("concept-belastingplichtige".into()),
            kind: Some("concept".into()),
            props: Some(PropsPatch::Merge(json!({ "version": 2 }))),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // 6. Changing body DOES trigger exactly 1 re-embed and updates FTS5
    c.update_node(
        &id,
        NodeUpdate {
            body: Some("Bijgewerkte definitie met uniek zoekwoord zeldzaamterm.".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    let hits = c
        .recall("zeldzaamterm", RecallOpts::text_only(10))
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, id);
}

#[tokio::test]
async fn query_nodes_booleans_kinds_layers_peildatum_and_pagination() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("demo")
        .build()
        .await
        .unwrap();

    // Seed diverse nodes across layers and kinds + metanodes
    c.add_node(
        Node::new("article", "Art 1 (active)", "Text 1")
            .slug("wbm_art_1")
            .layer("base")
            .props(json!({
                "archived": false,
                "valid_at": "2024-01-01",
                "valid_until": "2027-01-01",
                "meta": { "rank": 10 }
            })),
    )
    .await
    .unwrap();
    c.add_node(
        Node::new("article", "Art 2 (archived)", "Text 2")
            .slug("wbm_art_2")
            .layer("base")
            .props(json!({
                "archived": true,
                "valid_at": "2020-01-01",
                "valid_until": "2025-01-01",
                "meta": { "rank": 5 }
            })),
    )
    .await
    .unwrap();
    c.add_node(
        Node::new("article", "Art 3 (unbounded, no archived flag)", "Text 3")
            .slug("wbm_art_3")
            .layer("base")
            .props(json!({ "meta": { "rank": 20 } })),
    )
    .await
    .unwrap();
    c.add_node(
        Node::new("domain_concept", "Heffingsgrondslag", "Definitie")
            .slug("concept_heffing")
            .layer("concepts")
            .props(json!({ "review_status": "confirmed", "archived": false })),
    )
    .await
    .unwrap();
    c.add_node(
        Node::new("open_norm", "Redelijke termijn", "Vraag")
            .slug("norm_termijn")
            .layer("concepts")
            .props(json!({ "review_status": "proposed", "severity": "high" })),
    )
    .await
    .unwrap();
    c.add_node(
        Node::new("open_norm", "Other layer norm", "Vraag 2")
            .slug("norm_other")
            .layer("review")
            .props(json!({ "review_status": "proposed", "severity": "low" })),
    )
    .await
    .unwrap();
    // Metanodes must be excluded by default
    c.add_node(Node::new("relation", "refers to", "References"))
        .await
        .unwrap();
    c.add_node(Node::new("summary", "Theme 1", "Macro summary"))
        .await
        .unwrap();

    // 1. SQLite json_extract boolean binding (true -> 1, false -> 0)
    let archived = c
        .query_nodes(
            &NodeFilter::new()
                .kind("article")
                .prop(PropFilter::Eq("archived".into(), json!(true))),
        )
        .await
        .unwrap();
    assert_eq!(archived.len(), 1);
    assert_eq!(archived[0].label, "Art 2 (archived)");

    let not_archived = c
        .query_nodes(
            &NodeFilter::new()
                .kind("article")
                .prop(PropFilter::MissingOrEq("archived".into(), json!(false))),
        )
        .await
        .unwrap();
    assert_eq!(not_archived.len(), 2);
    assert_eq!(
        not_archived.iter().map(|n| n.label.as_str()).collect::<Vec<_>>(),
        vec!["Art 1 (active)", "Art 3 (unbounded, no archived flag)"]
    );

    let ne_archived = c
        .query_nodes(
            &NodeFilter::new()
                .kind("article")
                .prop(PropFilter::Ne("archived".into(), json!(true))),
        )
        .await
        .unwrap();
    assert_eq!(ne_archived.len(), 2);

    let in_bool = c
        .query_nodes(
            &NodeFilter::new()
                .kind("article")
                .prop(PropFilter::In("archived".into(), vec![json!(true)])),
        )
        .await
        .unwrap();
    assert_eq!(in_bool.len(), 1);
    assert_eq!(in_bool[0].label, "Art 2 (archived)");

    // 2. Half-open peildatum bounds: valid_at <= 2026-01-01 AND valid_until > 2026-01-01
    let peildatum_2026 = c
        .query_nodes(
            &NodeFilter::new()
                .kind("article")
                .prop(PropFilter::MissingOrLte("valid_at".into(), json!("2026-01-01")))
                .prop(PropFilter::MissingOrGt("valid_until".into(), json!("2026-01-01"))),
        )
        .await
        .unwrap();
    assert_eq!(peildatum_2026.len(), 2);
    assert!(peildatum_2026.iter().all(|n| n.label != "Art 2 (archived)"));

    // 3. Combined `kinds` + `layers` (4-ogen isolatie)
    let scoped = c
        .query_nodes(
            &NodeFilter::new()
                .kinds(["domain_concept", "open_norm"])
                .layers(["base", "concepts"]),
        )
        .await
        .unwrap();
    assert_eq!(scoped.len(), 2);
    assert_eq!(
        scoped.iter().map(|n| n.label.as_str()).collect::<Vec<_>>(),
        vec!["Heffingsgrondslag", "Redelijke termijn"]
    );

    // 4. Nested prop range + PropDesc sort + slug_prefix with underscore escaping
    let ranked = c
        .query_nodes(
            &NodeFilter::new()
                .kind("article")
                .slug_prefix("wbm_art_")
                .prop(PropFilter::Gte("meta.rank".into(), json!(10)))
                .order_by(NodeOrder::PropDesc("meta.rank".into())),
        )
        .await
        .unwrap();
    assert_eq!(
        ranked.iter().map(|n| n.label.as_str()).collect::<Vec<_>>(),
        vec!["Art 3 (unbounded, no archived flag)", "Art 1 (active)"]
    );

    // 5. Exists predicate & metanode exclusion
    let with_severity = c
        .query_nodes(&NodeFilter::new().prop(PropFilter::Exists("severity".into())))
        .await
        .unwrap();
    assert_eq!(with_severity.len(), 2);

    let default_all = c.query_nodes(&NodeFilter::new()).await.unwrap();
    assert_eq!(default_all.len(), 6);
    assert!(default_all
        .iter()
        .all(|n| n.kind != "relation" && n.kind != "summary"));

    // 6. Injection attempt in PropFilter path must be rejected
    assert!(c
        .query_nodes(
            &NodeFilter::new().prop(PropFilter::Eq("foo'); DROP TABLE node;--".into(), json!(1)))
        )
        .await
        .is_err());

    // 7. Pagination & > 500 rows without silent clamp
    let batch: Vec<Node> = (0..620)
        .map(|i| {
            Node::new("bulk_item", format!("Item {i:04}"), "body")
                .props(json!({ "idx": i }))
        })
        .collect();
    c.add_nodes(batch).await.unwrap();

    let total = c
        .count_nodes(&NodeFilter::new().kind("bulk_item"))
        .await
        .unwrap();
    assert_eq!(total, 620);

    let all_620 = c
        .query_nodes(&NodeFilter::new().kind("bulk_item").limit(1000))
        .await
        .unwrap();
    assert_eq!(all_620.len(), 620);

    let page2 = c
        .query_nodes(
            &NodeFilter::new()
                .kind("bulk_item")
                .order_by(NodeOrder::PropAsc("idx".into()))
                .limit(50)
                .offset(500),
        )
        .await
        .unwrap();
    assert_eq!(page2.len(), 50);
    assert_eq!(page2[0].label, "Item 0500");
    assert_eq!(page2[49].label, "Item 0549");
}

#[tokio::test]
async fn schema_v7_to_v8_migration_preserves_existing_rows() {
    let dir = std::env::temp_dir().join(format!("epistia-v7-v8-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("legacy-v7.db");

    // Seed a database and downgrade it to an exact v7 shape (no `props` column, no v8 index, schema_version='7')
    let existing_id = {
        let store = SqliteStore::open(&path).unwrap();
        let id = store
            .add_node("ns", Node::new("article", "Old Article", "Pre-v8 body"))
            .unwrap();
        let conn = store.conn();
        conn.execute_batch(
            "DROP INDEX IF EXISTS node_ns_layer_kind;
             ALTER TABLE node DROP COLUMN props;
             UPDATE meta SET value = '7' WHERE key = 'schema_version';",
        )
        .unwrap();
        id
    };

    // Reopen through Epistia — must transparently run v7 -> v8 migration
    let c = Epistia::builder()
        .sqlite(&path)
        .namespace("ns")
        .build()
        .await
        .unwrap();

    let old = c.store().get_node("ns", &existing_id).await.unwrap().unwrap();
    assert_eq!(old.label, "Old Article");
    assert_eq!(old.body, "Pre-v8 body");
    assert_eq!(old.props, None);

    // Existing row can now receive props cleanly
    c.update_node(
        &existing_id,
        NodeUpdate::merge_props(json!({ "migrated": true })),
    )
    .await
    .unwrap();
    let updated = c
        .query_nodes(&NodeFilter::new().prop(PropFilter::Eq("migrated".into(), json!(true))))
        .await
        .unwrap();
    assert_eq!(updated.len(), 1);
    assert_eq!(updated[0].id.as_deref(), Some(existing_id.as_str()));

    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn import_layer_preserves_node_props() {
    let src = Epistia::builder()
        .sqlite(":memory:")
        .namespace("ref")
        .build()
        .await
        .unwrap();
    let dst = Epistia::builder()
        .sqlite(":memory:")
        .namespace("work")
        .build()
        .await
        .unwrap();

    let nid = src
        .add_node(
            Node::new("article", "Artikel 1", "Wettekst")
                .props(json!({ "bwb_id": "BWBR0001", "archived": false })),
        )
        .await
        .unwrap();

    dst.import_layer_from_store(src.store(), "ref", None, "law-base", true, Some("ref.db"))
        .await
        .unwrap();

    let imported = dst.store().get_node("work", &nid).await.unwrap().unwrap();
    assert_eq!(imported.layer, "law-base");
    assert_eq!(
        imported.props,
        Some(json!({ "bwb_id": "BWBR0001", "archived": false }))
    );
}

#[tokio::test]
async fn embed_text_caps_huge_multibyte_body_while_keeping_full_sqlite_body() {
    let (emb, calls, seen) = SpyEmbedder::new();
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("demo")
        .embedder(emb)
        .build()
        .await
        .unwrap();

    // 25,000+ multi-byte UTF-8 chars with a unique tail marker
    let mut huge_body = "§1 Café €100 — ".repeat(1_700);
    huge_body.push_str(" TAIL_MARKER_FULL_TEXT_INTACT");
    let orig_chars = huge_body.chars().count();
    assert!(orig_chars > DEFAULT_MAX_EMBED_CHARS * 2);

    let capped = embed_text("Groot Artikel", &huge_body);
    assert!(capped.chars().count() <= DEFAULT_MAX_EMBED_CHARS);

    let id = c
        .add_node(Node::new("article", "Groot Artikel", huge_body.clone()))
        .await
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let sent = seen.lock().unwrap()[0].clone();
    assert!(sent.chars().count() <= DEFAULT_MAX_EMBED_CHARS);

    // Full body stays completely intact in SQLite & FTS5
    let stored = c.store().get_node("demo", &id).await.unwrap().unwrap();
    assert_eq!(stored.body, huge_body);
    let tail_hits = c
        .recall("TAIL_MARKER_FULL_TEXT_INTACT", RecallOpts::text_only(5))
        .await
        .unwrap();
    assert_eq!(tail_hits.len(), 1);
    assert_eq!(tail_hits[0].id, id);
}

#[tokio::test]
async fn validate_prop_path_quotes_hyphens_and_max_embed_chars_is_configurable() {
    assert_eq!(epistia::validate_prop_path("doc-id").unwrap(), r#"$."doc-id""#);
    assert_eq!(epistia::validate_prop_path("meta.sub-key").unwrap(), r#"$.meta."sub-key""#);
    assert_eq!(epistia::validate_prop_path("$.doc-id").unwrap(), r#"$."doc-id""#);
    assert!(epistia::validate_prop_path("$.$.bad").is_err());
    assert!(epistia::validate_prop_path("$.bad..path").is_err());

    let (emb, calls, seen) = SpyEmbedder::new();
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("demo")
        .embedder(emb)
        .max_embed_chars(64)
        .build()
        .await
        .unwrap();

    assert_eq!(c.max_embed_chars(), 64);

    let body = "A".repeat(200);
    let id = c
        .add_node(
            Node::new("article", "Hyphen Test", body.clone())
                .props(json!({ "doc-id": "DOC-0001", "meta": { "sub-key": "ok" } })),
        )
        .await
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(seen.lock().unwrap()[0].chars().count() <= 64);

    let stored = c.store().get_node("demo", &id).await.unwrap().unwrap();
    assert_eq!(stored.body, body);

    let hits = c
        .query_nodes(
            &NodeFilter::new()
                .kind("article")
                .prop(PropFilter::Eq("doc-id".into(), json!("DOC-0001")))
                .prop(PropFilter::Eq("meta.sub-key".into(), json!("ok"))),
        )
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id.as_deref(), Some(id.as_str()));
}

#[tokio::test]
async fn update_node_kind_only_syncs_node_vec_with_zero_reembed() {
    let (emb, calls, _seen) = SpyEmbedder::new();
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("demo")
        .embedder(emb)
        .build()
        .await
        .unwrap();

    let id = c
        .add_node(Node::new("draft_concept", "Heffing", "Definitie van heffing"))
        .await
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let mut before_opts = RecallOpts::semantic_only(5);
    before_opts.kind = Some("domain_concept".into());
    let before = c.recall("heffing", before_opts).await.unwrap();
    assert!(before.is_empty());

    // Vector-only query runs 1 embed call for the query string itself
    let calls_before_update = calls.load(Ordering::SeqCst);
    c.update_node(
        &id,
        NodeUpdate {
            kind: Some("domain_concept".into()),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(
        calls.load(Ordering::SeqCst),
        calls_before_update,
        "kind-only update must trigger 0 embedder calls"
    );

    let mut after_opts = RecallOpts::semantic_only(5);
    after_opts.kind = Some("domain_concept".into());
    let after = c.recall("heffing", after_opts).await.unwrap();
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].id, id);
    assert_eq!(after[0].kind, "domain_concept");
}

struct CountingContradictJudge {
    asks: Arc<AtomicUsize>,
}

#[async_trait]
impl epistia::judge::Judge for CountingContradictJudge {
    fn model(&self) -> &str {
        "counting-contradict-judge"
    }
    async fn caps(&self) -> Result<epistia::judge::JudgeCaps> {
        Ok(epistia::judge::JudgeCaps {
            max_choice: 32,
            min_choice: 2,
            max_score: 10,
            min_score: 2,
            max_state_bytes: 32_768,
            max_batch: 20,
            max_questions: 64,
        })
    }
    async fn ask(
        &self,
        state: &serde_json::Value,
        questions: &epistia::judge::Questions,
        opts: &epistia::ReasonOpts,
    ) -> Result<epistia::judge::Judgement> {
        self.asks.fetch_add(1, Ordering::SeqCst);
        let mut answers = std::collections::BTreeMap::new();
        for (qid, _) in questions.iter() {
            let p_true = 0.94f32;
            let mut probs = std::collections::BTreeMap::new();
            probs.insert("true".into(), p_true);
            probs.insert("false".into(), 1.0 - p_true);
            answers.insert(
                qid.clone(),
                epistia::judge::Answer {
                    qtype: epistia::judge::QType::Noul,
                    value: epistia::judge::AnswerValue::Bool(true),
                    probability: p_true,
                    margin: (p_true - 0.5).abs().max(opts.margin),
                    gate: epistia::judge::Gate::Accepted,
                    confidence: p_true,
                    probabilities: probs,
                    legend: None,
                },
            );
        }
        Ok(epistia::judge::Judgement {
            decision_id: None,
            state_sha256: epistia::judge::state_sha256(state),
            model: "counting-contradict-judge".into(),
            answers,
            usage: epistia::judge::Usage::default(),
            duration_ms: 1,
            retried: false,
            raw_request: "{}".into(),
            raw_response: "{}".into(),
        })
    }
}

#[tokio::test]
async fn contradict_batch_groups_multiple_overlapping_pairs_into_single_c1_call() {
    let asks = Arc::new(AtomicUsize::new(0));
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("demo")
        .judge(CountingContradictJudge {
            asks: Arc::clone(&asks),
        })
        .build()
        .await
        .unwrap();

    let s = c.add_node(Node::new("entity", "Kev", "Judge")).await.unwrap();
    let d1 = c.add_node(Node::new("entity", "Host1", "H1")).await.unwrap();
    let d2 = c.add_node(Node::new("entity", "Host2", "H2")).await.unwrap();
    let d3 = c.add_node(Node::new("entity", "Host3", "H3")).await.unwrap();
    let d_new = c.add_node(Node::new("entity", "HostNew", "HN")).await.unwrap();
    let rel = c.relation("runs_on", "Hosted on").await.unwrap();

    let e1 = c
        .add_edge(epistia::Edge {
            status: epistia::EdgeStatus::Confirmed,
            ..epistia::Edge::proposed(&s, &rel, &d1)
        })
        .await
        .unwrap();
    let e2 = c
        .add_edge(epistia::Edge {
            status: epistia::EdgeStatus::Confirmed,
            ..epistia::Edge::proposed(&s, &rel, &d2)
        })
        .await
        .unwrap();
    let e3 = c
        .add_edge(epistia::Edge {
            status: epistia::EdgeStatus::Confirmed,
            ..epistia::Edge::proposed(&s, &rel, &d3)
        })
        .await
        .unwrap();
    let e_past = c
        .add_edge(
            epistia::Edge {
                status: epistia::EdgeStatus::Confirmed,
                ..epistia::Edge::proposed(&s, &rel, &d1)
            }
            .valid_from("2024-01-01")
            .valid_until("2025-01-01"),
        )
        .await
        .unwrap();
    let e_new = c
        .add_edge(
            epistia::Edge::proposed(&s, &rel, &d_new).valid_from("2025-06-01"),
        )
        .await
        .unwrap();

    let results = c
        .contradict_batch(
            &[
                (e1.clone(), e_new.clone()),
                (e2.clone(), e_new.clone()),
                (e3.clone(), e_new.clone()),
                (e_past.clone(), e_new.clone()),
            ],
            epistia::ReasonOpts::default(),
        )
        .await
        .unwrap();

    assert_eq!(asks.load(Ordering::SeqCst), 1, "all 3 overlapping pairs must batch into 1 C1 call");
    assert_eq!(results.len(), 4);
    for r in &results[..3] {
        assert_eq!(r.2.value, epistia::judge::AnswerValue::Bool(true));
        assert!(r.3.is_some());
    }
    // Disjoint temporal pair is resolved deterministically with 0 judge questions
    assert_eq!(results[3].2.value, epistia::judge::AnswerValue::Bool(false));
    assert!(results[3].3.is_none());
}

#[tokio::test]
async fn edge_props_validation_rfc7396_merge_query_expand_and_undo_redo() {
    use epistia::app::{capture_graph_bundle, redo_last, undo_last, NewAuditEvent};
    use epistia::{Edge, EdgeFilter, EdgeStatus, EdgeUpdate, ExpandOpts, Node, PropFilter, PropsPatch};
    use serde_json::json;

    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("qual")
        .build()
        .await
        .unwrap();

    let model = c.add_node(Node::new("entity", "Liquid d1.3", "Decision model")).await.unwrap();
    let bench_sf = c.add_node(Node::new("entity", "SciFact", "Scientific claim benchmark")).await.unwrap();
    let bench_lm = c.add_node(Node::new("entity", "LoCoMo", "Long-context memory benchmark")).await.unwrap();
    let rel = c.add_node(Node::new("relation", "evaluated_on", "Model evaluated on benchmark")).await.unwrap();

    // Validation rejects non-object edge.props
    let bad = Edge::proposed(&model, &rel, &bench_sf).props(json!(["not-an-object"]));
    assert!(c.add_edge(bad).await.is_err());

    // Add two qualified edges with distinct scopes
    let e_sf = c
        .add_edge(Edge {
            status: EdgeStatus::Confirmed,
            ..Edge::proposed(&model, &rel, &bench_sf).props(json!({
                "dataset": "SciFact",
                "metric": "3-way-acc",
                "score": 0.83,
                "split": "dev"
            }))
        })
        .await
        .unwrap();
    let e_lm = c
        .add_edge(Edge {
            status: EdgeStatus::Confirmed,
            ..Edge::proposed(&model, &rel, &bench_lm).props(json!({
                "dataset": "LoCoMo",
                "metric": "auroc",
                "score": 0.979,
                "split": "adversarial"
            }))
        })
        .await
        .unwrap();
    c.store().set_edge_judgement("qual", &e_sf, 0.91, "confirmed").await.unwrap();

    // query_edges with PropFilter
    let high_scores = c
        .query_edges(
            &EdgeFilter::new()
                .rel_label("evaluated_on")
                .prop(PropFilter::Gte("score".into(), json!(0.90))),
        )
        .await
        .unwrap();
    assert_eq!(high_scores.len(), 1);
    assert_eq!(high_scores[0].id, e_lm);
    assert_eq!(high_scores[0].props.as_ref().unwrap()["dataset"], "LoCoMo");

    // ExpandOpts::edge_prop filters traversal deterministically
    let sub_sf = c
        .expand(
            ExpandOpts::from(&[&model])
                .hops(1)
                .edge_prop(PropFilter::Eq("dataset".into(), json!("SciFact"))),
        )
        .await
        .unwrap();
    assert_eq!(sub_sf.edges.len(), 1);
    assert_eq!(sub_sf.edges[0].id, e_sf);
    assert_eq!(sub_sf.edges[0].props.as_ref().unwrap()["split"], "dev");
    assert!(sub_sf.nodes.iter().any(|n| n.id == bench_sf));
    assert!(!sub_sf.nodes.iter().any(|n| n.id == bench_lm));

    // RFC 7396 merge patch on edge.props + atomic Undo/Redo preserving props & judge_p
    let before = capture_graph_bundle(&c, &[model.clone(), bench_sf.clone()], std::slice::from_ref(&e_sf))
        .await
        .unwrap();
    assert!(c
        .update_edge(
            &e_sf,
            &EdgeUpdate::merge_props(json!({
                "score": 0.843,
                "split": null,
                "verified_by": "peer-review"
            })),
        )
        .await
        .unwrap());
    let after = capture_graph_bundle(&c, &[model.clone(), bench_sf.clone()], std::slice::from_ref(&e_sf))
        .await
        .unwrap();
    let updated = c.store().get_edge("qual", &e_sf).await.unwrap().unwrap();
    let up = updated.props.as_ref().unwrap();
    assert_eq!(up["dataset"], "SciFact");
    assert_eq!(up["score"], 0.843);
    assert!(up.get("split").is_none(), "null in RFC 7396 merge patch must delete key");
    assert_eq!(up["verified_by"], "peer-review");

    // Record audit event, undo, verify original props & judge_p restored, then redo!
    let app = c.app_store().expect("sqlite has AppStore");
    app.record_audit_event(
        "qual",
        NewAuditEvent {
            scope: "test".into(),
            actor: "agent".into(),
            origin: "manual".into(),
            action: "update_edge_props".into(),
            summary: "Patch SciFact edge qualifiers".into(),
            target_ids: vec![e_sf.clone()],
            meta_json: json!({}),
            before,
            after,
            undoable: true,
            linked_event_id: None,
        },
    )
    .await
    .unwrap();

    undo_last(&c, "agent").await.unwrap().expect("undoable");
    let undone = c.store().get_edge("qual", &e_sf).await.unwrap().unwrap();
    assert_eq!(undone.props.as_ref().unwrap()["score"], 0.83);
    assert_eq!(undone.props.as_ref().unwrap()["split"], "dev");
    assert!((undone.judge_p.unwrap() - 0.91).abs() < 1e-6);

    redo_last(&c, "agent").await.unwrap().expect("redoable");
    let redone = c.store().get_edge("qual", &e_sf).await.unwrap().unwrap();
    assert_eq!(redone.props.as_ref().unwrap()["score"], 0.843);
    assert!(redone.props.as_ref().unwrap().get("split").is_none());
    assert!((redone.judge_p.unwrap() - 0.91).abs() < 1e-6);

    // Clear props via Replace(None)
    c.update_edge(&e_sf, &EdgeUpdate { props: Some(PropsPatch::Replace(None)), ..Default::default() })
        .await
        .unwrap();
    assert!(c.store().get_edge("qual", &e_sf).await.unwrap().unwrap().props.is_none());
}
