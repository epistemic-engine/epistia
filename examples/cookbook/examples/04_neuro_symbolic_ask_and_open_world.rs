//! Example 04 — Neuro-Symbolic Query Plans (`epistia-ask`), Honest Uncertainty, Traversal & Invariants
//!
//! Run from the repository root:
//! ```bash
//! cargo run --example 04_neuro_symbolic_ask_and_open_world
//! ```
//!
//! What this demonstrates (100% offline using a tiny deterministic mock `Judge`):
//! 1. **Zero-router `EvidencePack`** (`mode: "fast"` + `include_source_spans: true`) returning
//!    hybrid recall hits, 1-hop neighborhood edges, and verbatim source quotes in <1 ms.
//! 2. **Deterministic N-hop Graph Traversal (`SymbolicKind::Traverse`)**: tracing the
//!    downstream impact chain from a shared dependency in 1 SQL/BFS call (0 LLM, 0 Judge).
//! 3. **Declarative Completeness Gate (`SymbolicKind::CheckInvariants`)**: verifying in 0 ms
//!    that every `service` has an `owned_by` relation and a `tier` property — catching
//!    exact violating nodes automatically.
//! 4. **Honest Open-World Negation (`QueryPlan::NegatedClaim`)**: asking whether
//!    `SearchService` does NOT use `Elasticsearch` when no evidence exists returns
//!    `AskStatus::OpenWorldUnproven` instead of hallucinating "yes".
//! 5. **Batched Claim Verification (`QueryPlan::BatchAtomicClaims`)**: verifying multiple
//!    claims in one bounded-parallel Judge run with per-claim probability, margin, and gate.
//!
//! To use a real calibrated Judge in production (System One Jev, Google `gemini-decision-1`, or local Kev):
//! ```ignore
//! let c = Epistia::builder()
//!     .sqlite("./platform.db") // reads ./platform.db.yaml (Jev / Gemini / Kev)
//!     .build()
//!     .await?;
//! ```

use std::collections::BTreeMap;

use async_trait::async_trait;
use epistia::judge::Usage;
use epistia::{
    Answer, AnswerValue, Edge, EdgeStatus, Epistia, Gate, Judge, JudgeCaps, Judgement, Node, QType,
    Questions, ReasonOpts,
};
use epistia_ask::{
    execute_plan_with_opts, AskStatus, BatchClaimItem, ExecuteOpts, InvariantRule, PropCondition,
    QueryPlan, RelationRequirement, SymbolicKind,
};
use serde_json::{json, Value};

/// Tiny offline calibrated Judge illustrating the `Judge` trait contract.
/// Replace with `epistia::judge::systemone(...)` or `epistia::judge::gemini(...)` in production.
struct DemoJudge;

#[async_trait]
impl Judge for DemoJudge {
    fn model(&self) -> &str {
        "demo-calibrated-judge"
    }

    async fn caps(&self) -> epistia::Result<JudgeCaps> {
        Ok(JudgeCaps {
            max_choice: 32,
            min_choice: 2,
            max_score: 10,
            min_score: 1,
            max_state_bytes: 32_000,
            max_batch: 16,
            max_questions: 16,
        })
    }

    async fn ask(
        &self,
        state: &Value,
        questions: &Questions,
        _opts: &ReasonOpts,
    ) -> epistia::Result<Judgement> {
        let state_text = state.to_string().to_ascii_lowercase();
        let q_json = questions.to_json();
        let mut answers = BTreeMap::new();
        if let Some(map) = q_json.as_object() {
            for (qid, qdef) in map {
                let instr = qdef["instructions"]
                    .as_str()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                // Simple grounded demo rules:
                // - "redis" mentioned in state -> strongly supported (p=0.96)
                // - "mysql" mentioned as explicitly prohibited -> strongly refuted (p=0.04)
                // - anything absent -> uncertain / below margin (p=0.52 -> Open-World!)
                let ans = if qid == "explicit_refutation" {
                    // Only explicitly ruled out when the state says "forbids mysql"
                    if instr.contains("mysql") && state_text.contains("forbids mysql") {
                        Answer {
                            qtype: QType::Noul,
                            value: AnswerValue::Bool(true),
                            probability: 0.96,
                            margin: 0.46,
                            gate: Gate::Accepted,
                            confidence: 0.96,
                            probabilities: BTreeMap::from([("true".into(), 0.96), ("false".into(), 0.04)]),
                            legend: None,
                        }
                    } else {
                        Answer {
                            qtype: QType::Noul,
                            value: AnswerValue::Bool(false),
                            probability: 0.95,
                            margin: 0.45,
                            gate: Gate::Accepted,
                            confidence: 0.95,
                            probabilities: BTreeMap::from([("true".into(), 0.05), ("false".into(), 0.95)]),
                            legend: None,
                        }
                    }
                } else if instr.contains("redis") && state_text.contains("redis") {
                    Answer {
                        qtype: QType::Noul,
                        value: AnswerValue::Bool(true),
                        probability: 0.96,
                        margin: 0.46,
                        gate: Gate::Accepted,
                        confidence: 0.96,
                        probabilities: BTreeMap::from([("true".into(), 0.96), ("false".into(), 0.04)]),
                        legend: None,
                    }
                } else if instr.contains("elasticsearch") || instr.contains("mysql") {
                    // Not entailed by the graph (p_true = 0.04)
                    Answer {
                        qtype: QType::Noul,
                        value: AnswerValue::Bool(false),
                        probability: 0.96,
                        margin: 0.46,
                        gate: Gate::Accepted,
                        confidence: 0.96,
                        probabilities: BTreeMap::from([("true".into(), 0.04), ("false".into(), 0.96)]),
                        legend: None,
                    }
                } else {
                    // Genuine borderline uncertainty (e.g. Kubernetes not clearly confirmed/denied)
                    Answer {
                        qtype: QType::Noul,
                        value: AnswerValue::Bool(true),
                        probability: 0.52,
                        margin: 0.02,
                        gate: Gate::BelowMargin,
                        confidence: 0.52,
                        probabilities: BTreeMap::from([("true".into(), 0.52), ("false".into(), 0.48)]),
                        legend: None,
                    }
                };
                answers.insert(qid.clone(), ans);
            }
        }
        Ok(Judgement {
            model: self.model().into(),
            answers,
            usage: Usage { input_tokens: 120, output_tokens: 0 },
            state_sha256: epistia::judge::state_sha256(state),
            raw_request: "{}".into(),
            raw_response: "{}".into(),
            decision_id: None,
            duration_ms: 2,
            retried: false,
        })
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("cloud")
        .judge(DemoJudge)
        .build()
        .await?;

    // Seed a small platform dependency graph with verbatim source provenance
    let src_text = "Checkout API depends on Auth Gateway and caches sessions in Redis. \
                    Security policy explicitly forbids MySQL in production.";
    let src_id = c
        .add_source("doc://architecture/platform-2026.md", Some("text/markdown"), src_text)
        .await?;

    let checkout = c
        .add_node(
            Node::new("service", "Checkout API", "Processes customer orders and uses Redis for sessions.")
                .slug("svc-checkout")
                .props(json!({ "tier": "critical" })),
        )
        .await?;
    let auth = c
        .add_node(
            Node::new("service", "Auth Gateway", "Issues short-lived JWTs; security policy forbids MySQL.")
                .slug("svc-auth")
                .props(json!({ "tier": "critical" })),
        )
        .await?;
    let search = c
        .add_node(
            Node::new("service", "Search Service", "Full-text product catalog index.")
                .slug("svc-search")
                // Notice: intentionally missing `tier` prop and `owned_by` edge!
                .props(json!({})),
        )
        .await?;
    let redis = c
        .add_node(Node::new("datastore", "Redis", "In-memory session store.").slug("db-redis"))
        .await?;
    let team_core = c
        .add_node(Node::new("team", "Core Platform", "Owns tier-1 infrastructure.").slug("team-core"))
        .await?;

    c.add_mention(&checkout, &src_id, 0, src_text.len() as i64).await?;
    c.add_mention(&auth, &src_id, 0, src_text.len() as i64).await?;

    let rel_dep = c.add_node(Node::new("relation", "depends_on", "Service depends on dependency.")).await?;
    let rel_uses = c.add_node(Node::new("relation", "uses_cache", "Service caches state in datastore.")).await?;
    let rel_owned = c.add_node(Node::new("relation", "owned_by", "Service is maintained by team.")).await?;

    for (s, r, d) in [
        (&checkout, &rel_dep, &auth),
        (&checkout, &rel_uses, &redis),
        (&checkout, &rel_owned, &team_core),
        (&auth, &rel_owned, &team_core),
    ] {
        let mut e = Edge::proposed(s, r, d);
        e.status = EdgeStatus::Confirmed;
        c.add_edge(e).await?;
    }

    // 1. Zero-router EvidencePack (fast mode: 0 LLM, 0 Judge, verbatim source spans!)
    let pack = execute_plan_with_opts(
        &c,
        &QueryPlan::EvidencePack {
            query: "Checkout Redis".into(),
            mode: "fast".into(),
            node_kind: None,
            props: vec![],
            top_k: Some(5),
            hops: Some(1),
            max_edges: Some(20),
            include_source_spans: true,
            max_spans_per_item: Some(2),
            as_of: None,
            layers: None,
        },
        &ExecuteOpts {
            include_source_spans: true,
            ..Default::default()
        },
    )
    .await?;
    println!(
        "[1] EvidencePack (fast, 0 LLM): status={:?}, seeds={}, neighbors={}, edges={}, source_spans={}",
        pack.status,
        pack.data["seeds"].as_array().map(|a| a.len()).unwrap_or(0),
        pack.data["neighbors"].as_array().map(|a| a.len()).unwrap_or(0),
        pack.data["edges"].as_array().map(|a| a.len()).unwrap_or(0),
        pack.source_spans.len()
    );
    assert!(!pack.source_spans.is_empty());

    // 2. Deterministic N-hop impact traversal (`Traverse` mode="reachable")
    let impact = execute_plan_with_opts(
        &c,
        &QueryPlan::SymbolicCheck {
            check: SymbolicKind::Traverse {
                mode: "reachable".into(),
                start_ids: vec![],
                start_slugs: vec!["svc-checkout".into()],
                target_ids: vec![],
                target_slugs: vec![],
                direction: Some("out".into()),
                rel_labels: vec![],
                layers: None,
                stop_layers: vec![],
                max_hops: Some(3),
                max_nodes: Some(50),
                max_edges: Some(100),
                include_tentative: false,
            },
            as_of: None,
            layers: None,
        },
        &ExecuteOpts::default(),
    )
    .await?;
    let reached = impact.data["nodes"].as_array().map(|a| a.len()).unwrap_or(0);
    println!("[2] Deterministic Traverse from `svc-checkout`: reached {reached} nodes (0 LLM, 0 Judge).");
    assert!(reached >= 3);

    // 3. Declarative Completeness Gate (`CheckInvariants`) in 1 SQL pass
    let gate = execute_plan_with_opts(
        &c,
        &QueryPlan::SymbolicCheck {
            check: SymbolicKind::CheckInvariants {
                rules: vec![InvariantRule {
                    id: "every_service_owned_and_tiered".into(),
                    description: Some("Every service must have an owner team and a tier prop.".into()),
                    kinds: Some(vec!["service".into()]),
                    layers: None,
                    slug_prefix: None,
                    props: vec![],
                    require_relation: Some(RelationRequirement {
                        rel_labels: vec!["owned_by".into()],
                        direction: Some("out".into()),
                        target_layers: None,
                        target_kinds: Some(vec!["team".into()]),
                        min_count: 1,
                        max_count: None,
                        include_tentative: false,
                    }),
                    require_props: vec![PropCondition {
                        path: "tier".into(),
                        op: "exists".into(),
                        value: None,
                    }],
                }],
                max_violations_per_rule: Some(20),
            },
            as_of: None,
            layers: None,
        },
        &ExecuteOpts::default(),
    )
    .await?;
    println!(
        "[3] CheckInvariants gate: status={:?}, violations={}",
        gate.status,
        gate.data["total_violations"]
    );
    assert_eq!(gate.status, AskStatus::CounterexampleFound);
    assert_eq!(gate.data["total_violations"], 1); // Caught `Search Service`!
    let _ = search;

    // 4. Honest Open-World Negation:
    //    (a) Absence of evidence -> `OpenWorldUnproven` (NEVER fabricated!)
    //    (b) Explicit prohibition in source -> `Supported`
    let neg_unknown = execute_plan_with_opts(
        &c,
        &QueryPlan::NegatedClaim {
            positive_claim: "Search Service uses Elasticsearch".into(),
            as_of: None,
            layers: None,
        },
        &ExecuteOpts::default(),
    )
    .await?;
    let neg_forbidden = execute_plan_with_opts(
        &c,
        &QueryPlan::NegatedClaim {
            positive_claim: "Auth Gateway uses MySQL".into(),
            as_of: None,
            layers: None,
        },
        &ExecuteOpts::default(),
    )
    .await?;
    println!(
        "[4] Open-World NegatedClaim:\n    - 'Search Service does NOT use Elasticsearch' -> {:?} (unmentioned = unproven)\n    - 'Auth Gateway does NOT use MySQL'          -> {:?} (explicitly forbidden in source)",
        neg_unknown.status, neg_forbidden.status
    );
    assert_eq!(neg_unknown.status, AskStatus::OpenWorldUnproven);
    assert_eq!(neg_forbidden.status, AskStatus::Supported);

    // 5. Batched claim verification in one Judge sweep
    let batch = execute_plan_with_opts(
        &c,
        &QueryPlan::BatchAtomicClaims {
            claims: vec![
                BatchClaimItem::Tagged {
                    id: "c1".into(),
                    claim: "Checkout API uses Redis".into(),
                },
                BatchClaimItem::Tagged {
                    id: "c2".into(),
                    claim: "Auth Gateway uses MySQL".into(),
                },
                BatchClaimItem::Tagged {
                    id: "c3".into(),
                    claim: "Checkout API runs on Kubernetes".into(),
                },
            ],
            concurrency: Some(3),
            as_of: None,
            layers: None,
        },
        &ExecuteOpts::default(),
    )
    .await?;
    println!("[5] BatchAtomicClaims results:");
    for item in batch.data["claims"].as_array().unwrap() {
        println!(
            "    - [{}] '{}' -> status={}",
            item["id"].as_str().unwrap_or(""),
            item["claim"].as_str().unwrap_or(""),
            item["status"].as_str().unwrap_or("")
        );
    }

    println!("OK — Example 04 completed.");
    Ok(())
}
