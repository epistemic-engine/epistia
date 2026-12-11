//! Example 01 — Stackable Overlay Layers, Bi-Temporal Time-Travel (`as_of`) & Structured `node.props`
//!
//! Run from the repository root:
//! ```bash
//! cargo run --example 01_layers_and_bitemporal
//! ```
//!
//! What this demonstrates (100% offline, zero providers required):
//! 1. **Stackable overlay layers** (`base` readonly specs + `decisions` + `audit`) with
//!    first-class cross-layer edges and strict SQL-level layer visibility (e.g. an independent
//!    auditor seeing only `["base", "audit"]`, never `decisions`).
//! 2. **Write protection**: attempting to mutate a `readonly` layer is rejected by the store.
//! 3. **Structured `node.props`** (Schema v8): domain metadata kept strictly outside FTS5
//!    and vector embeddings, updated via `NodeUpdate::merge_props` (0 embedder calls) and
//!    queried deterministically with `NodeFilter` + `PropFilter`.
//! 4. **Bi-temporal time-travel (`valid_from`, `valid_until`, `as_of`)**: inspecting what
//!    database a service ran on in June 2025 vs. today without deleting history.
//!
//! To use a persistent SQLite file + live providers (Ollama / OpenRouter / Gemini / PostgreSQL):
//! ```ignore
//! let c = Epistia::builder()
//!     .sqlite("./architecture.db") // auto-loads ./architecture.db.yaml sidecar
//!     // .postgres("postgres://user:pass@localhost:5432/epistia") // with feature `postgres`
//!     .namespace("platform")
//!     .build()
//!     .await?;
//! ```

use epistia::{
    Edge, EdgeStatus, Epistia, ExpandOpts, LayerMeta, Node, NodeFilter, NodeUpdate, PropFilter,
    RecallOpts,
};
use serde_json::json;

#[tokio::main]
async fn main() -> epistia::Result<()> {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("platform")
        .build()
        .await?;

    // 1. Seed authoritative infrastructure specs in `base`, then lock `base` as readonly.
    let billing_api = c
        .add_node(
            Node::new("service", "Billing API", "Handles recurring invoices and webhooks.")
                .slug("svc-billing")
                .layer("base")
                .props(json!({
                    "tier": "critical",
                    "owner": "payments-team",
                    "sla_pct": 99.95
                })),
        )
        .await?;

    let pg15 = c
        .add_node(
            Node::new("datastore", "PostgreSQL 15", "Legacy primary relational cluster.")
                .slug("db-pg15")
                .layer("base")
                .props(json!({ "status": "retired", "eol_year": 2025 })),
        )
        .await?;

    let pg17 = c
        .add_node(
            Node::new("datastore", "PostgreSQL 17 + pgvector", "Current primary cluster with HNSW vectors.")
                .slug("db-pg17")
                .layer("base")
                .props(json!({ "status": "active", "eol_year": 2029 })),
        )
        .await?;

    let runs_on = c
        .add_node(
            Node::new("relation", "runs_on", "Service persists its primary state on datastore.")
                .layer("base"),
        )
        .await?;

    // Lock `base` as readonly and register two mutable overlay layers on top.
    c.upsert_layer(LayerMeta {
        name: "base".into(),
        label: Some("Authoritative Specs".into()),
        color: Some("#64748b".into()),
        description: Some("Immutable imported infrastructure inventory.".into()),
        readonly: true,
        source_ref: Some("cmdb://inventory/2026".into()),
        sort_order: 0,
    })
    .await?;

    c.upsert_layer(LayerMeta {
        name: "decisions".into(),
        label: Some("Architecture Decisions".into()),
        color: Some("#3b82f6".into()),
        description: Some("Engineering ADRs and migration timeline.".into()),
        readonly: false,
        source_ref: None,
        sort_order: 1,
    })
    .await?;

    c.upsert_layer(LayerMeta {
        name: "audit".into(),
        label: Some("Independent Audit".into()),
        color: Some("#10b981".into()),
        description: Some("Four-eyes compliance review layer.".into()),
        readonly: false,
        source_ref: None,
        sort_order: 2,
    })
    .await?;

    // Verify readonly guard on `base`
    let blocked = c
        .add_node(Node::new("service", "Unauthorized Edit", "Should fail").layer("base"))
        .await;
    assert!(blocked.is_err(), "readonly layer must reject writes");
    println!("[1] Readonly guard verified: writes to `base` are rejected.");

    // 2. Stack cross-layer bi-temporal edges in `decisions`:
    //    Billing API ran on PostgreSQL 15 in 2024..2026-01-01, then migrated to PostgreSQL 17.
    let mut old_edge = Edge::proposed(&billing_api, &runs_on, &pg15)
        .layer("decisions")
        .valid_from("2024-01-01")
        .valid_until("2026-01-01");
    old_edge.status = EdgeStatus::Confirmed;
    c.add_edge(old_edge).await?;

    let mut new_edge = Edge::proposed(&billing_api, &runs_on, &pg17)
        .layer("decisions")
        .valid_from("2026-01-01");
    new_edge.status = EdgeStatus::Confirmed;
    c.add_edge(new_edge).await?;

    let adr_node = c
        .add_node(
            Node::new(
                "adr",
                "ADR-014: Migrate Billing to PostgreSQL 17",
                "Chosen for pgvector HNSW support and unified GraphStore + AppStore storage.",
            )
            .slug("adr-014")
            .layer("decisions")
            .props(json!({ "review_status": "draft", "cost_impact": "neutral" })),
        )
        .await?;

    // 3. Independent `audit` finding in its own overlay layer
    let audit_finding = c
        .add_node(
            Node::new(
                "audit_note",
                "PCI-DSS Encryption Check",
                "Verified TLS 1.3 and disk encryption on Billing API cluster.",
            )
            .slug("audit-pci-01")
            .layer("audit")
            .props(json!({ "severity": "low", "passed": true })),
        )
        .await?;

    // 4. Bi-temporal time-travel via ExpandOpts::as_of(...)
    let in_2025 = c
        .expand(
            ExpandOpts::from(&[billing_api.as_str()])
                .hops(1)
                .as_of("2025-06-15")
                .layers(&["base", "decisions"]),
        )
        .await?;
    let in_2026 = c
        .expand(
            ExpandOpts::from(&[billing_api.as_str()])
                .hops(1)
                .as_of("2026-06-15")
                .layers(&["base", "decisions"]),
        )
        .await?;

    let labels_2025: Vec<&str> = in_2025.nodes.iter().map(|n| n.label.as_str()).collect();
    let labels_2026: Vec<&str> = in_2026.nodes.iter().map(|n| n.label.as_str()).collect();
    println!("[2] Bi-temporal time-travel from Billing API:");
    println!("    as_of 2025-06-15 -> {labels_2025:?}");
    println!("    as_of 2026-06-15 -> {labels_2026:?}");
    assert!(labels_2025.contains(&"PostgreSQL 15") && !labels_2025.contains(&"PostgreSQL 17 + pgvector"));
    assert!(labels_2026.contains(&"PostgreSQL 17 + pgvector") && !labels_2026.contains(&"PostgreSQL 15"));

    // 5. Zero-embed structured `node.props` RFC 7396 merge patch + deterministic SQL filter
    c.update_node(
        &adr_node,
        NodeUpdate::merge_props(json!({
            "review_status": "approved",
            "approved_by": "architecture-board"
        })),
    )
    .await?;

    let approved_adrs = c
        .query_nodes(
            &NodeFilter::default()
                .layers(["decisions"])
                .prop(PropFilter::Eq("review_status".into(), json!("approved"))),
        )
        .await?;
    assert_eq!(approved_adrs.len(), 1);
    println!(
        "[3] Deterministic query_nodes (layer=decisions, review_status=approved): {} -> props={}",
        approved_adrs[0].label,
        approved_adrs[0].props.as_ref().unwrap()
    );

    // Notice `props` are strictly excluded from FTS5 search:
    let prop_leak = c
        .recall("architecture-board", RecallOpts::text_only(5))
        .await?;
    assert!(prop_leak.is_empty(), "node.props must never pollute FTS5");

    // 6. Strict four-eyes layer isolation: auditor querying ["base", "audit"] never sees `decisions`!
    let auditor_hits = c
        .recall(
            "Billing PostgreSQL encryption",
            RecallOpts::text_only(10).layers(&["base", "audit"]),
        )
        .await?;
    let auditor_ids: Vec<&str> = auditor_hits.iter().map(|h| h.id.as_str()).collect();
    assert!(auditor_ids.contains(&audit_finding.as_str()));
    assert!(!auditor_ids.contains(&adr_node.as_str()));
    println!(
        "[4] Layer-scoped recall ([\"base\", \"audit\"]): {} hits, 0 leaks from `decisions`.",
        auditor_hits.len()
    );

    println!("OK — Example 01 completed.");
    Ok(())
}
