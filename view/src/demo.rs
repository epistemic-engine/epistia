//! Built-in 1-command Studio demo seeder (`epistia-view --demo`).
//!
//! Creates a rich, self-contained SQLite database demonstrating:
//! - Multi-layer knowledge graph (`base`, `architecture`, `evaluation`)
//! - Structured `node.props` strictly separate from clean `node.body`
//! - Confirmed & proposed edges
//! - Isolated Schema v9 `app_documents`, `app_threads`/`app_messages`,
//!   audited Undo/Redo events with real `GraphStateBundle`s, and Trash
//!   (including a deliberate slug conflict on restore).

use std::path::Path;

use epistia::app::{AppDocumentInput, NewAuditEvent};
use epistia::{BatchOp, Epistia, Edge, EdgeStatus, LayerMeta, Node, NodeUpdate, PropsPatch};
use serde_json::json;

pub async fn seed_demo_db(db_path: &Path) -> Result<String, Box<dyn std::error::Error>> {
    let _ = std::fs::remove_file(db_path);
    let _ = std::fs::remove_file(format!("{}-wal", db_path.display()));
    let _ = std::fs::remove_file(format!("{}-shm", db_path.display()));

    let ns = "demo";
    let c = Epistia::builder().sqlite(db_path).namespace(ns).build().await?;

    // Overlay layers
    c.upsert_layer(LayerMeta {
        name: "architecture".into(),
        label: Some("Architecture & Components".into()),
        description: Some("Core systems and storage layers".into()),
        source_ref: None,
        color: Some("#38bdf8".into()),
        readonly: false,
        sort_order: 10,
    })
    .await?;
    c.upsert_layer(LayerMeta {
        name: "evaluation".into(),
        label: Some("Benchmarks & Findings".into()),
        description: Some("Measured metrics and open-world epistemic checks".into()),
        source_ref: None,
        color: Some("#c084fc".into()),
        readonly: false,
        sort_order: 20,
    })
    .await?;

    // Base sources
    let sqlite = c
        .add_node(
            Node::new(
                "entity",
                "SQLite + sqlite-vec",
                "Embedded single-file relational store combining FTS5 BM25 full-text search with cosine vector search.",
            )
            .slug("storage-sqlite")
            .props(json!({ "role": "storage", "zero_infra": true, "schema_version": 9 })),
        )
        .await?;

    let kev = c
        .add_node(
            Node::new(
                "entity",
                "System One (Kev)",
                "Calibrated decision model producing zero-output-token probability distributions for binary entailment, choice, and scoring.",
            )
            .slug("judge-kev")
            .props(json!({ "role": "judge", "calibrated": true, "output_tokens": 0 })),
        )
        .await?;

    // Architecture overlay
    let epistia_node = c
        .add_node(
            Node::new(
                "concept",
                "Epistia Core",
                "Local-first knowledge graph engine with hybrid RRF recall, bi-temporal edges, overlay layers, and isolated application state.",
            )
            .layer("architecture")
            .slug("epistia-core")
            .props(json!({ "language": "Rust", "status": "active", "traits": ["GraphStore", "AppStore"] })),
        )
        .await?;

    let corroboration = c
        .add_node(
            Node::new(
                "concept",
                "Multi-Source Corroboration",
                "Independent evidence rows are aggregated via damped log-odds so repeated corroborating sources promote tentative facts without inflating single-source noise.",
            )
            .layer("architecture")
            .slug("concept-corroboration")
            .props(json!({ "alpha_default": 0.70, "status": "confirmed" })),
        )
        .await?;

    // Soft-deleted v1 draft claiming the same slug as the active Open-World node (deliberate slug-conflict demo in Trash!)
    let open_world_draft = c
        .add_node(
            Node::new(
                "concept",
                "Open-World Semantics (v1 draft)",
                "Early draft before D35 negation decomposition and explicit counterexample_found outcomes were finalized.",
            )
            .layer("architecture")
            .slug("concept-open-world")
            .props(json!({ "status": "draft", "superseded_by": "Open-World Semantics" })),
        )
        .await?;
    c.soft_delete_node(&open_world_draft).await?;

    let open_world = c
        .add_node(
            Node::new(
                "concept",
                "Open-World Semantics",
                "Unmentioned facts remain open_world_unproven rather than fabricated as false; negations and quantifiers are decomposed into deterministic SQL checks and atomic positive claims.",
            )
            .layer("architecture")
            .slug("concept-open-world")
            .props(json!({ "status": "confirmed", "guard": "D35" })),
        )
        .await?;

    // Evaluation overlay
    let bench_recall = c
        .add_node(
            Node::new(
                "claim",
                "Sub-50ms Hybrid Recall",
                "Combined FTS5 + sqlite-vec RRF recall completes under 50ms on local workstation databases with zero external services.",
            )
            .layer("evaluation")
            .slug("claim-recall-latency")
            .props(json!({ "p50_ms": 18, "verified": true })),
        )
        .await?;

    let bench_uncertainty = c
        .add_node(
            Node::new(
                "claim",
                "Zero Fabricated Certainty",
                "Below-margin claims and conflicting sources are returned explicitly as uncertain or conflicting instead of collapsed into a confident guess.",
            )
            .layer("evaluation")
            .slug("claim-honest-uncertainty")
            .props(json!({ "default_margin": 0.20, "status": "draft" })),
        )
        .await?;

    // Relations & edges
    let rel_uses = c
        .relation("uses", "The subject relies on or integrates the object component.")
        .await?;
    let rel_implements = c
        .relation("implements", "The subject provides the mechanism described by the object.")
        .await?;
    let rel_validates = c
        .relation("validates", "The benchmark or claim empirically supports the subject.")
        .await?;

    for (src, rel, dst, layer, status) in [
        (&epistia_node, &rel_uses, &sqlite, "architecture", EdgeStatus::Confirmed),
        (&epistia_node, &rel_uses, &kev, "architecture", EdgeStatus::Confirmed),
        (&epistia_node, &rel_implements, &corroboration, "architecture", EdgeStatus::Confirmed),
        (&epistia_node, &rel_implements, &open_world, "architecture", EdgeStatus::Confirmed),
        (&bench_recall, &rel_validates, &sqlite, "evaluation", EdgeStatus::Confirmed),
        (&bench_uncertainty, &rel_validates, &open_world, "evaluation", EdgeStatus::Proposed),
    ] {
        let mut e = Edge::proposed(src, rel, dst).layer(layer);
        e.status = status;
        c.add_edge(e).await?;
    }

    // Isolated App State: Documents, Threads, Audit & Undo/Redo
    let app = c.app()?;
    app.put_document(
        AppDocumentInput::new("brief", "welcome")
            .title("Welcome to Epistia Studio Demo")
            .body_text(
                "# Epistia Studio Demo\n\n\
                 Explore the **knowledge graph** in the Explore tab, inspect **isolated application state** here in App State, \
                 and try **Settings** to connect your local Ollama, OpenAI, or System One (Kev) servers.\n\n\
                 - Try **Undo / Redo** under *Audit & Undo/Redo*\n\
                 - Try **Restore** under *Trash* (notice automatic slug-conflict handling on `concept-open-world`!)",
            )
            .data_json(json!({
                "mode": "demo",
                "schema_version": 9,
                "features": ["hybrid-recall", "overlay-layers", "app-store", "undo-redo", "soft-delete"]
            })),
    )
    .await?;

    app.put_document(
        AppDocumentInput::new("settings", "workspace")
            .title("Demo Workspace Preferences")
            .body_text("Structured application preferences stored completely outside the knowledge graph.")
            .data_json(json!({ "theme": "dark", "auto_verify": true, "language": "auto" })),
    )
    .await?;

    app.append_message(
        "onboarding/tour",
        "user",
        "Why does Epistia separate app_documents and app_threads from the knowledge graph?",
        json!({ "focus_label": "Epistia Core" }),
    )
    .await?;
    let m2 = app
        .append_message(
            "onboarding/tour",
            "assistant",
            "Keeping chat transcripts, drafts, and audit logs in dedicated AppStore tables guarantees that recall, FTS5, embeddings, and graph reasoning stay 100% pure — while still living in the same zero-config database.",
            json!({
                "citations": [epistia_node, sqlite],
                "proposed_actions": [
                    { "action": "claim.confirm", "summary": "Confirm Zero Fabricated Certainty claim" }
                ],
                "applied_action_indices": []
            }),
        )
        .await?;
    app.patch_message_meta(&m2.id, json!({ "applied_action_indices": [0] }))
        .await?;

    // Audited mutation #1: confirm bench_uncertainty props
    let before_edit = app
        .capture_graph_bundle(std::slice::from_ref(&bench_uncertainty), &[])
        .await?;
    c.apply_batch(vec![BatchOp::UpdateNode {
        id: bench_uncertainty.clone(),
        update: NodeUpdate {
            props: Some(PropsPatch::Merge(json!({ "status": "confirmed", "verified_by": "demo-suite" }))),
            ..Default::default()
        },
        embedding: None,
    }])
    .await?;
    let after_edit = app
        .capture_graph_bundle(std::slice::from_ref(&bench_uncertainty), &[])
        .await?;
    app.record_audit_event(NewAuditEvent {
        scope: "evaluation".into(),
        actor: "demo-user".into(),
        origin: "manual".into(),
        action: "claim.confirm".into(),
        summary: "Confirmed 'Zero Fabricated Certainty' claim metadata".into(),
        target_ids: vec![bench_uncertainty],
        meta_json: json!({ "old_status": "draft", "new_status": "confirmed" }),
        before: before_edit,
        after: after_edit,
        undoable: true,
        linked_event_id: None,
    })
    .await?;

    // Audited mutation #2: soft-delete a legacy concept (undoable AND restorable in Trash)
    let legacy = c
        .add_node(
            Node::new(
                "concept",
                "Legacy Chunk Store",
                "Deprecated flat chunking approach replaced by graph-aware reading units.",
            )
            .layer("architecture")
            .slug("legacy-chunk-store")
            .props(json!({ "deprecated": true })),
        )
        .await?;
    let before_del = app
        .capture_graph_bundle(std::slice::from_ref(&legacy), &[])
        .await?;
    c.soft_delete_node(&legacy).await?;
    let after_del = app
        .capture_graph_bundle(std::slice::from_ref(&legacy), &[])
        .await?;
    app.record_audit_event(NewAuditEvent {
        scope: "architecture".into(),
        actor: "demo-user".into(),
        origin: "manual".into(),
        action: "concept.delete".into(),
        summary: "Moved 'Legacy Chunk Store' to Trash".into(),
        target_ids: vec![legacy],
        meta_json: json!({ "reason": "replaced by graph-aware ingestion" }),
        before: before_del,
        after: after_del,
        undoable: true,
        linked_event_id: None,
    })
    .await?;

    Ok(ns.to_string())
}
