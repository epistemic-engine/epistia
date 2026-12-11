//! Live Phase 4 verification against `kev:9b-nvfp4` on 192.0.2.29.
//! Ignored by default — run with:
//!   cargo test --test live_reason -- --ignored --nocapture
//!
//! Exercises P1 (entailment + status policy), P2 (reason with p_relevant),
//! P5 (canonicalization of a synonym relation) on a real server-inventory
//! graph. All judge calls are archived to /tmp/epistia-live-decisions.json
//! (D8 — the calibration-archive gap closed for future runs).

use epistia::judge::{self, Judge};
use epistia::{AnswerValue, Epistia, Edge, EdgeStatus, Node, ReasonOpts};
use serde_json::{json, Value};

const BASE: &str = "http://127.0.0.1:11434";
const MODEL: &str = "kev:9b-nvfp4";

#[tokio::test]
#[ignore = "needs the live Ollama server; discovery + patterns take several minutes"]
async fn live_reasoning_patterns() {
    let j = judge::systemone(BASE, MODEL, None);
    let caps = j.caps().await.unwrap();
    eprintln!("caps: {caps:?}");

    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("servers")
        .judge(j.clone())
        .build()
        .await
        .unwrap();

    // graph: hosts and services, explicit ids for readable assertions.
    // Bodies carry the IPs (as Servers.md does) — entailment needs positive
    // support in the state; unstated facts correctly produce hedges (cat. E).
    c.add_node(Node::new("entity", "mac-mini", "Mac mini with 16 GB memory at 192.0.2.29").id("mac-mini")).await.unwrap();
    c.add_node(Node::new("entity", "mimir", "PostgreSQL server at 192.0.2.55").id("mimir")).await.unwrap();
    c.add_node(Node::new("entity", "ollama", "Ollama model server for embeddings and decisions at 192.0.2.29").id("ollama")).await.unwrap();
    c.add_node(Node::new("entity", "docling", "Docling document processing server at 192.0.2.29").id("docling")).await.unwrap();
    let runs_on = c.relation("runs on", "The subject is hosted and executed on the object machine.").await.unwrap();
    eprintln!("relation 'runs on': {}", runs_on);

    // P1: three proposed edges — two true, one false
    c.add_edge(Edge { id: Some("e-ollama".into()), ..Edge::proposed("ollama", &runs_on, "mac-mini") }).await.unwrap();
    c.add_edge(Edge { id: Some("e-docling".into()), ..Edge::proposed("docling", &runs_on, "mac-mini") }).await.unwrap();
    c.add_edge(Edge { id: Some("e-mimir".into()), ..Edge::proposed("mimir", &runs_on, "mac-mini") }).await.unwrap();
    let results = c.entail_pending(ReasonOpts::default()).await.unwrap();
    for r in &results {
        eprintln!("P1 {}: {:?} p={:.4} gate={:?} -> {}", r.edge_id, r.answer.value, r.answer.probability, r.answer.gate, r.status.as_str());
    }
    let by_id: std::collections::HashMap<_, _> = results.iter().map(|r| (r.edge_id.clone(), r)).collect();
    assert_eq!(by_id["e-ollama"].status, EdgeStatus::Confirmed);
    assert_eq!(by_id["e-docling"].status, EdgeStatus::Confirmed);
    // Safety property: the false edge must never be confirmed. Kev may
    // reject outright or hedge below the margin (D45 leaves it proposed) —
    // both are correct; a silent confirmation is not.
    assert_ne!(by_id["e-mimir"].status, EdgeStatus::Confirmed);

    // P2: reason over the graph
    let ra = c.reason("which server provides PostgreSQL?", ReasonOpts::default()).await.unwrap();
    eprintln!("P2 winner: {:?} p={:.4} margin={:.4} gate={:?}", ra.answer.value, ra.answer.probability, ra.answer.margin, ra.answer.gate);
    for h in &ra.hits {
        eprintln!("  hit {} p_relevant={:?}", h.label, h.p_relevant);
    }
    assert_eq!(ra.answer.value, AnswerValue::Choice("mimir".into()));
    assert!(ra.hits.iter().any(|h| h.id == "mimir" && h.p_relevant.is_some()));
    assert!(ra.provenance.decision_id.is_some());

    // archive every decision (D8): state hash + raw request/response
    let list = c.store().decisions_list(c.namespace(), None, 200).await.unwrap();
    let mut rows = Vec::new();
    for d in list {
        if let Some(rec) = c.store().get_decision(&d.id).await.unwrap() {
            rows.push(json!({
                "id": rec.id,
                "qtype": rec.qtype,
                "state_sha256": rec.state_sha256,
                "model": rec.model,
                "request": serde_json::from_str::<serde_json::Value>(&rec.request).unwrap_or(Value::Null),
                "response": serde_json::from_str::<serde_json::Value>(&rec.response).unwrap_or(Value::Null),
            }));
        }
    }
    std::fs::write("/tmp/epistia-live-decisions.json", serde_json::to_string_pretty(&rows).unwrap()).unwrap();
    eprintln!("archived {} decisions to /tmp/epistia-live-decisions.json", rows.len());
}
