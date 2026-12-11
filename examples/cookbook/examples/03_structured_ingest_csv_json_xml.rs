//! Example 03 — Structure-First 0-LLM Ingestion of CSV, JSON & XML (`epistia-ingest` + `epistia-ask`)
//!
//! Run from the repository root:
//! ```bash
//! cargo run --example 03_structured_ingest_csv_json_xml
//! ```
//!
//! What this demonstrates (100% offline, 0 LLM calls, 100% lossless):
//! 1. **CSV with preamble, European decimals, provisional markers (`2026*`) & footnotes:**
//!    auto-detects `;` delimiter, strips footnotes into `root.props.footnotes`, auto-groups
//!    rows by low-cardinality dimension column (`Region`), and stores typed numeric values
//!    in `record_group` `node.props`.
//! 2. **Nested JSON:** preserves exact `json_path` and scalar metadata in `node.props`.
//! 3. **Narrative XML:** preserves `xpath`, `xml_attrs`, and marks narrative elements with
//!    `content_class = "narrative"` ready for optional Layer-2 semantic evaluation.
//! 4. **Zero-LLM deterministic querying (`epistia_ask::execute_plan`):** queries exact
//!    ingested records via `SymbolicKind::QueryNodes` in <1 ms with zero hallucination.
//! 5. **Idempotency:** re-ingesting identical CSV creates 0 duplicate nodes or edges.

use epistia::Epistia;
use epistia_ask::{execute_plan, PropCondition, QueryPlan, SymbolicKind};
use epistia_ingest::{ingest_structured, StructuredFormat, StructuredIngestOpts};
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("datasets")
        .build()
        .await?;

    // 1. European-formatted CSV with title preamble, semicolon delimiter, provisional 2026*, and footnotes
    let csv_data = "\
Regional Renewable Energy Share (%)
Region;Year;Share_Pct
North;2024;41,2
North;2025;45,8
North;2026*;49,3
South;2024;32,0
South;2025;36,4
South;2026*;40,1
West;2024;50,5
West;2025;54,0
West;2026*;58,2
Source: National Energy Statistics 2026
* Provisional figures subject to revision
";

    let csv_opts = StructuredIngestOpts {
        source_uri: "file://data/renewable_share_2026.csv".into(),
        title: Some("Regional Renewable Energy Share".into()),
        layer: "base".into(),
        ..Default::default()
    };
    let csv_rep = ingest_structured(&c, csv_data, StructuredFormat::Csv, &csv_opts).await?;
    println!(
        "[1] CSV ingested (0 LLM calls): {} rows, grouped_by={:?}, nodes_created={}, footnotes={:?}",
        csv_rep.row_count, csv_rep.grouped_by, csv_rep.nodes_created, csv_rep.footnotes
    );
    assert_eq!(csv_rep.row_count, 9);
    assert_eq!(csv_rep.grouped_by.as_deref(), Some("Region"));
    assert_eq!(csv_rep.footnotes.len(), 2);

    // Re-ingest identical CSV -> 100% idempotent (0 new nodes!)
    let repeat_rep = ingest_structured(&c, csv_data, StructuredFormat::Csv, &csv_opts).await?;
    assert_eq!(repeat_rep.nodes_created, 0);
    println!("[2] Re-ingest idempotency verified: nodes_created = {}", repeat_rep.nodes_created);

    // 2. Nested JSON configuration / service manifest
    let json_data = r#"{
      "service": "telemetry-gateway",
      "sla": { "availability": 99.99, "region": "eu-west-1" },
      "retention_policy": "All structured telemetry events are retained for 365 days in hot storage and archived for 5 years in encrypted cold storage to satisfy regional compliance audits."
    }"#;
    let json_rep = ingest_structured(
        &c,
        json_data,
        StructuredFormat::Json,
        &StructuredIngestOpts {
            source_uri: "file://config/telemetry-gateway.json".into(),
            title: Some("Telemetry Gateway Manifest".into()),
            layer: "base".into(),
            ..Default::default()
        },
    )
    .await?;
    println!(
        "[3] JSON ingested: root={}, nodes_created={}, edges_created={}",
        json_rep.root_node_id, json_rep.nodes_created, json_rep.edges_created
    );

    // 3. Narrative XML document with attributes and XPath provenance
    let xml_data = r#"<policy id="POL-2026">
      <section number="1" topic="retention">
        <clause id="C1">Customer billing records must be retained in immutable audit storage for at least seven calendar years following contract termination.</clause>
        <clause id="C2">Personal identifiers must be anonymized within thirty days once the statutory retention period has elapsed.</clause>
      </section>
    </policy>"#;
    let xml_rep = ingest_structured(
        &c,
        xml_data,
        StructuredFormat::Xml,
        &StructuredIngestOpts {
            source_uri: "file://policies/retention-policy.xml".into(),
            title: Some("Data Retention Policy XML".into()),
            layer: "base".into(),
            ..Default::default()
        },
    )
    .await?;
    println!(
        "[4] XML ingested: root={}, nodes_created={}, edges_created={}",
        xml_rep.root_node_id, xml_rep.nodes_created, xml_rep.edges_created
    );

    // 4. Deterministic 0-LLM query over the ingested CSV record groups via epistia-ask!
    let plan = QueryPlan::SymbolicCheck {
        check: SymbolicKind::QueryNodes {
            kinds: Some(vec!["record_group".into()]),
            layers: Some(vec!["base".into()]),
            slug_prefix: None,
            props: vec![PropCondition {
                path: "group_key".into(),
                op: "eq".into(),
                value: Some(json!("Region")),
            }],
            include_body: false,
            order_by: Some("label_asc".into()),
            limit: Some(20),
            offset: None,
        },
        as_of: None,
        layers: Some(vec!["base".into()]),
    };
    let res = execute_plan(&c, &plan, None).await?;
    let rows = res.data["nodes"].as_array().expect("nodes array");
    assert_eq!(rows.len(), 3);
    println!("[5] Deterministic epistia-ask QueryNodes returned all {} regions:", rows.len());
    for node in rows {
        let label = node["label"].as_str().unwrap_or("");
        let count = node["props"]["rows"].as_array().map(|a| a.len()).unwrap_or(0);
        println!("    - {label} ({count} typed rows in node.props)");
    }

    println!("OK — Example 03 completed.");
    Ok(())
}
