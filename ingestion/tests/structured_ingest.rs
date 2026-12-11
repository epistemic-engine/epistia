//! Acceptance tests for Structure-First Structured Document Ingest (Packages A + B).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use epistia::{Epistia, Node, NodeFilter};
use epistia_ingest::{
    detect_input_kind, evaluate_structured_nodes, ingest_structured, InputKind, Llm,
    StructuredEvalMode, StructuredFormat, StructuredIngestOpts,
};

struct MockEvalLlm {
    calls: Arc<AtomicUsize>,
    reply: String,
}

#[async_trait]
impl Llm for MockEvalLlm {
    fn model(&self) -> &str {
        "mock-eval-llm"
    }
    async fn complete(&self, _system: &str, _user: &str) -> Result<String, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.reply.clone())
    }
}

#[test]
fn intake_router_classifies_binary_structured_and_markdown_deterministically() {
    assert_eq!(
        detect_input_kind(Some("report.pdf"), b"%PDF-1.7\n..."),
        InputKind::BinaryDocument
    );
    assert_eq!(
        detect_input_kind(Some("table__80889ned.csv"), b"Regio;Jaar;Tarief\nA;2025;88,5\n"),
        InputKind::Structured {
            format: StructuredFormat::Csv
        }
    );
    assert_eq!(
        detect_input_kind(Some("data.json"), br#"{"a": 1}"#),
        InputKind::Structured {
            format: StructuredFormat::Json
        }
    );
    assert_eq!(
        detect_input_kind(Some("act.xml"), b"<?xml version=\"1.0\"?><doc/>"),
        InputKind::Structured {
            format: StructuredFormat::Xml
        }
    );
    // Extensionless content sniffing
    assert_eq!(
        detect_input_kind(None, b"A;B;C\n1;2;3\n4;5;6\n"),
        InputKind::Structured {
            format: StructuredFormat::Csv
        }
    );
    // Markdown pipe tables MUST stay MarkdownOrText (never misclassified as CSV!)
    assert_eq!(
        detect_input_kind(None, b"| Col1 | Col2 |\n| --- | --- |\n| A | B |\n"),
        InputKind::MarkdownOrText
    );
}

#[tokio::test]
async fn statistical_12x9_csv_groups_provinces_parses_eu_decimals_is_idempotent_and_evaluates_in_one_call() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("stats")
        .build()
        .await
        .unwrap();

    // Seed an existing domain concept so Layer-2 can link the dataset to it
    c.add_node(Node::new(
        "concept",
        "Provincial Surcharge",
        "Regional surcharge rate applied annually per province.",
    ))
    .await
    .unwrap();

    // Build realistic 12 provinces x 9 years = 108 rows + BOM + `;` + EU decimals + 2026* + footnotes
    let provinces = [
        "Groningen (PV)",
        "Friesland (PV)",
        "Drenthe (PV)",
        "Overijssel (PV)",
        "Flevoland (PV)",
        "Gelderland (PV)",
        "Utrecht (PV)",
        "Noord-Holland (PV)",
        "Zuid-Holland (PV)",
        "Zeeland (PV)",
        "Noord-Brabant (PV)",
        "Limburg (PV)",
    ];
    let mut csv = String::from("\u{feff}\"Provincial Surcharge Rates 2018-2026\"\n\"Regio's\";\"Perioden\";\"Tarief (%)\"\n");
    for (p_idx, prov) in provinces.iter().enumerate() {
        for yr in 2018..=2026 {
            let yr_str = if yr == 2026 {
                "2026*".to_string()
            } else {
                yr.to_string()
            };
            let val = format!("{:.1}", 75.5 + p_idx as f64 + (yr - 2018) as f64 * 0.5)
                .replace('.', ",");
            csv.push_str(&format!("\"{prov}\";\"{yr_str}\";\"{val}\"\n"));
        }
    }
    csv.push_str("\"Bron: Statistics Office\"\n\"* Voorlopige cijfers\"\n");

    let opts = StructuredIngestOpts {
        source_uri: "file:///data/provincial_rates.csv".into(),
        title: Some("Provincial Rates".into()),
        layer: "base".into(),
        reference_date: Some("2026-01-01".into()),
        ..StructuredIngestOpts::default()
    };

    // Layer 1: 0 LLM calls!
    let rep = ingest_structured(&c, &csv, StructuredFormat::Csv, &opts)
        .await
        .unwrap();
    assert!(!rep.unchanged);
    assert_eq!(rep.row_count, 108);
    assert_eq!(rep.grouped_by.as_deref(), Some("Regio's"));
    assert!(!rep.stored_in_app_table);
    assert_eq!(rep.nodes_created, 13, "expected 1 dataset + 12 record_group nodes");
    assert_eq!(rep.edges_created, 12, "expected 12 part_of edges");
    assert_eq!(
        rep.footnotes,
        vec!["Bron: Statistics Office", "* Voorlopige cijfers"]
    );

    // Deterministic query_nodes returns all 12 record_group nodes with 0 LLM calls!
    let groups = c
        .query_nodes(
            &NodeFilter::new()
                .layers(["base"])
                .kinds(["record_group"])
                .limit(50),
        )
        .await
        .unwrap();
    assert_eq!(groups.len(), 12);

    // Verify European decimal parsing (`75,5` -> 75.5) and `2026*` provisional marker
    let gron = groups
        .iter()
        .find(|n| n.label.contains("Groningen (PV)"))
        .expect("Groningen group exists");
    let rows = gron.props.as_ref().unwrap()["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 9);
    assert_eq!(rows[0]["Tarief (%)"].as_f64(), Some(75.5));
    assert_eq!(rows[8]["Perioden"].as_str(), Some("2026*"));
    assert_eq!(rows[8]["provisional"].as_bool(), Some(true));
    assert_eq!(rows[8]["footnote_marker"].as_str(), Some("*"));

    // Idempotency: re-ingesting identical CSV produces 0 new nodes/edges
    let rep2 = ingest_structured(&c, &csv, StructuredFormat::Csv, &opts)
        .await
        .unwrap();
    assert!(rep2.unchanged);
    assert_eq!(rep2.nodes_created, 0);
    assert_eq!(rep2.edges_created, 0);

    // Layer 2 selective evaluation: exactly 1 LLM call (never 108 row-by-row prose claims!)
    let llm_calls = Arc::new(AtomicUsize::new(0));
    let mock_llm = MockEvalLlm {
        calls: Arc::clone(&llm_calls),
        reply: serde_json::json!({
            "summary": "Annual surcharge percentages for all 12 provinces from 2018 through 2026.",
            "caveats": ["2026* figures are provisional according to footnotes."],
            "related_existing_concepts": [
                {"label": "Provincial Surcharge", "relation": "provides_data_for", "note": "Official provincial rate series"}
            ]
        })
        .to_string(),
    };
    let eval_opts = StructuredIngestOpts {
        eval_mode: StructuredEvalMode::Auto,
        semantic_layer: Some("knowledge".into()),
        ..opts
    };
    let erep = evaluate_structured_nodes(&c, &mock_llm, &rep.root_node_id, &eval_opts)
        .await
        .unwrap();
    assert_eq!(llm_calls.load(Ordering::SeqCst), 1);
    assert_eq!(erep.llm_calls, 1);
    assert_eq!(erep.claims_created, 1);
    assert_eq!(erep.concept_links_created, 1);
    assert_eq!(erep.caveats.len(), 1);
}

#[tokio::test]
async fn large_1000_row_csv_overflows_cleanly_to_app_store_without_graph_node_explosion() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("big")
        .build()
        .await
        .unwrap();

    // 1,000 unique IDs (no low-cardinality grouping column) -> exceeds max_graph_records = 250
    let mut csv = String::from("id,code,amount\n");
    for i in 1..=1000 {
        csv.push_str(&format!("ROW-{i:04},CODE-{i:04},{:.2}\n", i as f64 * 1.25));
    }

    let opts = StructuredIngestOpts {
        source_uri: "file:///data/transactions_1000.csv".into(),
        title: Some("Transactions 1000".into()),
        max_graph_records: 250,
        ..StructuredIngestOpts::default()
    };
    let rep = ingest_structured(&c, &csv, StructuredFormat::Csv, &opts)
        .await
        .unwrap();
    assert_eq!(rep.row_count, 1000);
    assert!(rep.stored_in_app_table);
    assert_eq!(rep.nodes_created, 1, "must NOT create 1,000 graph nodes!");
    assert_eq!(rep.edges_created, 0);

    let key = rep.app_table_key.expect("app_table_key populated");
    let app_doc = c
        .app()
        .unwrap()
        .get_document("structured_table", &key)
        .await
        .unwrap()
        .expect("full typed table stored in AppStore");
    assert_eq!(app_doc.data_json["row_count"], 1000);
    assert_eq!(app_doc.data_json["rows"].as_array().unwrap().len(), 1000);
}

#[tokio::test]
async fn nested_json_and_narrative_xml_preserve_paths_attrs_and_idref_links() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("doc")
        .build()
        .await
        .unwrap();

    // 1. Nested JSON with scalar metadata + long narrative text field
    let json_payload = serde_json::json!({
        "metadata": {
            "source": "Registry",
            "version": "2.1"
        },
        "policies": [
            {
                "id": "pol-1",
                "title": "Data Retention",
                "text": "All transactional audit logs must be retained in immutable storage for at least seven calendar years and verified quarterly against cryptographic checksums."
            }
        ]
    })
    .to_string();

    let jrep = ingest_structured(
        &c,
        &json_payload,
        StructuredFormat::Json,
        &StructuredIngestOpts {
            source_uri: "file:///spec/policy.json".into(),
            title: Some("Policy Spec".into()),
            min_narrative_chars: 80,
            ..StructuredIngestOpts::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(jrep.content_class, "mixed");
    let jsecs = c
        .query_nodes(&NodeFilter::new().kinds(["structured_section"]).limit(20))
        .await
        .unwrap();
    assert!(jsecs.iter().any(|n| n.props.as_ref().unwrap()["json_path"] == "$.metadata"));
    assert!(jsecs.iter().any(|n| {
        let p = n.props.as_ref().unwrap();
        p["json_path"] == "$.policies[0]" && p["content_class"] == "narrative"
    }));

    // 2. Narrative regulatory XML with attributes + id/href cross-reference
    let xml_payload = r#"<?xml version="1.0" encoding="UTF-8"?>
<regulation title="Sample Regulation">
  <chapter nr="1">
    <article id="art-4" nr="4">
      <p>Every operator shall maintain an accurate, auditable registry of all active systems and notify the supervisory body within fourteen days of any material change.</p>
    </article>
    <article id="art-5" nr="5" ref="art-4">
      <p>Exemptions from the notification requirement in Article 4 apply only when an automated cryptographic audit trail is continuously published to the compliance gateway.</p>
    </article>
  </chapter>
</regulation>"#;

    let xrep = ingest_structured(
        &c,
        xml_payload,
        StructuredFormat::Xml,
        &StructuredIngestOpts {
            source_uri: "file:///laws/sample.xml".into(),
            min_narrative_chars: 80,
            ..StructuredIngestOpts::default()
        },
    )
    .await
    .unwrap();
    assert!(xrep.nodes_created >= 4);

    let all_secs = c
        .query_nodes(&NodeFilter::new().kinds(["structured_section"]).limit(50))
        .await
        .unwrap();
    let art4 = all_secs
        .iter()
        .find(|n| {
            n.props
                .as_ref()
                .and_then(|p| p.get("xml_attrs"))
                .and_then(|a| a.get("nr"))
                == Some(&serde_json::json!("4"))
        })
        .expect("article nr=4 node exists");
    let art4_props = art4.props.as_ref().unwrap();
    assert_eq!(art4_props["content_class"], "narrative");
    assert_eq!(art4_props["xpath"], "/regulation/chapter/article[1]");

    // Verify deterministic XML id/ref `references` edge was created between art-5 -> art-4
    let edges = c
        .store()
        .resolved_edges("doc", &[epistia::EdgeStatus::Confirmed], None)
        .await
        .unwrap();
    assert!(
        edges.iter().any(|e| e.rel_label == "references"),
        "expected deterministic XML id/ref `references` edge, got: {:?}",
        edges.iter().map(|e| &e.rel_label).collect::<Vec<_>>()
    );
}
