//! Offline integration tests for `epistia-ask` (zero network calls).
//! Exercises the full 4-stage pipeline (Router -> Core Executor -> Deterministic
//! Aggregator -> Optional D6 Narrator) plus all QueryPlan variants and Open-World
//! truth tables.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use epistia::judge::{
    state_sha256, Answer, AnswerValue, Gate, Judge, JudgeCaps, Judgement, QType, Questions,
    ReasonOpts, Usage,
};
use epistia::{Epistia, Edge, EdgeStatus, Node};
use epistia_ask::{
    execute_plan, parse_plan, AskOpts, AskStatus, Asker, Llm, QueryPlan, SymbolicKind,
};
use serde_json::{json, Value};

#[derive(Clone)]
enum MockReply {
    Noul(f32),
    Choice(Vec<(String, f32)>),
}

type MockHandler = Box<dyn FnMut(&str, &str, Option<&[String]>) -> MockReply + Send>;

struct ScriptedJudge {
    handler: Mutex<MockHandler>,
    calls: Mutex<usize>,
    states: Arc<Mutex<Vec<Value>>>,
}

impl ScriptedJudge {
    fn new<F>(f: F) -> Self
    where
        F: FnMut(&str, &str, Option<&[String]>) -> MockReply + Send + 'static,
    {
        Self {
            handler: Mutex::new(Box::new(f)),
            calls: Mutex::new(0),
            states: Arc::new(Mutex::new(Vec::new())),
        }
    }
    fn states_handle(&self) -> Arc<Mutex<Vec<Value>>> {
        self.states.clone()
    }
    fn call_count(&self) -> usize {
        *self.calls.lock().unwrap()
    }
}

#[async_trait]
impl Judge for ScriptedJudge {
    fn model(&self) -> &str {
        "mock-kev"
    }
    async fn caps(&self) -> epistia::Result<JudgeCaps> {
        Ok(JudgeCaps {
            max_choice: 26,
            min_choice: 2,
            max_score: 10,
            min_score: 2,
            max_state_bytes: 64 * 1024,
            max_batch: 20,
            max_questions: 64,
        })
    }
    async fn ask(
        &self,
        state: &Value,
        questions: &Questions,
        opts: &ReasonOpts,
    ) -> epistia::Result<Judgement> {
        *self.calls.lock().unwrap() += 1;
        self.states.lock().unwrap().push(state.clone());
        let q_json = questions.to_json();
        let mut answers = BTreeMap::new();
        let mut raw_answers = serde_json::Map::new();
        let mut h = self.handler.lock().unwrap();

        if let Some(map) = q_json.as_object() {
            for (qid, qdef) in map {
                let qtype = qdef["type"].as_str().unwrap_or("noul");
                let prompt = qdef["instructions"].as_str().unwrap_or("");
                if qtype == "choice" {
                    let keys: Vec<String> = qdef["criteria"]
                        .as_object()
                        .map(|m| m.keys().cloned().collect())
                        .unwrap_or_default();
                    let MockReply::Choice(dist) = h(qid, prompt, Some(&keys)) else {
                        panic!("expected Choice reply for {qid}");
                    };
                    let mut probs = BTreeMap::new();
                    for (k, v) in dist {
                        probs.insert(k, v);
                    }
                    let mut sorted: Vec<(&String, &f32)> = probs.iter().collect();
                    sorted.sort_by(|a, b| b.1.total_cmp(a.1));
                    let winner = sorted[0].0.clone();
                    let p1 = *sorted[0].1;
                    let p2 = sorted.get(1).map(|x| *x.1).unwrap_or(0.0);
                    let margin = p1 - p2;
                    let gate = if margin >= opts.margin {
                        Gate::Accepted
                    } else {
                        Gate::BelowMargin
                    };
                    raw_answers.insert(
                        qid.clone(),
                        json!({"type": "choice", "choice": winner, "probabilities": probs}),
                    );
                    answers.insert(
                        qid.clone(),
                        Answer {
                            qtype: QType::Choice,
                            value: AnswerValue::Choice(winner),
                            probability: p1,
                            margin,
                            gate,
                            confidence: p1,
                            probabilities: probs,
                            legend: None,
                        },
                    );
                } else {
                    let MockReply::Noul(p_true) = h(qid, prompt, None) else {
                        panic!("expected Noul reply for {qid}");
                    };
                    let val = p_true > 0.5;
                    let prob = if val { p_true } else { 1.0 - p_true };
                    let margin = (p_true - 0.5).abs();
                    let gate = if margin >= opts.margin {
                        Gate::Accepted
                    } else {
                        Gate::BelowMargin
                    };
                    let mut probs = BTreeMap::new();
                    probs.insert("true".to_string(), p_true);
                    probs.insert("false".to_string(), 1.0 - p_true);
                    raw_answers.insert(qid.clone(), json!({"type": "noul", "noul": p_true}));
                    answers.insert(
                        qid.clone(),
                        Answer {
                            qtype: QType::Noul,
                            value: AnswerValue::Bool(val),
                            probability: prob,
                            margin,
                            gate,
                            confidence: prob,
                            probabilities: probs,
                            legend: None,
                        },
                    );
                }
            }
        }

        Ok(Judgement {
            model: "mock-kev".into(),
            answers,
            usage: Usage {
                input_tokens: 120,
                output_tokens: 0,
            },
            state_sha256: state_sha256(state),
            raw_request: json!({"state": state, "questions": q_json}).to_string(),
            raw_response: json!({"answers": raw_answers}).to_string(),
            decision_id: None,
            duration_ms: 5,
            retried: false,
        })
    }
}

struct MockLlm {
    replies: Mutex<Vec<String>>,
}

impl MockLlm {
    fn new(replies: Vec<&str>) -> Self {
        Self {
            replies: Mutex::new(replies.into_iter().rev().map(String::from).collect()),
        }
    }
}

#[async_trait]
impl Llm for MockLlm {
    fn model(&self) -> &str {
        "mock-router-llm"
    }
    async fn complete(&self, _system: &str, _user: &str) -> Result<String, String> {
        self.replies
            .lock()
            .unwrap()
            .pop()
            .ok_or_else(|| "MockLlm ran out of scripted replies".into())
    }
}

async fn homelab_fixture(judge: Arc<ScriptedJudge>) -> Arc<Epistia> {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("homelab")
        .judge(judge as Arc<dyn Judge>)
        .build()
        .await
        .unwrap();

    let mac = c
        .add_node(Node::new("entity", "MacMini", "16 GB host at 192.0.2.29."))
        .await
        .unwrap();
    let doc = c
        .add_node(Node::new("entity", "Docling", "Document parser service."))
        .await
        .unwrap();
    let kev = c
        .add_node(Node::new("entity", "Kev", "System One judge via Ollama."))
        .await
        .unwrap();
    let sindri = c
        .add_node(Node::new("entity", "Sindri", "Development VM at 192.0.2.70 exposing VS Code."))
        .await
        .unwrap();
    let brokkr = c
        .add_node(Node::new("entity", "Brokkr", "Development VM at 192.0.2.71 exposing VS Code."))
        .await
        .unwrap();
    let mimir = c
        .add_node(Node::new("entity", "Mimir", "PostgreSQL database server at 192.0.2.55."))
        .await
        .unwrap();

    let hosted = c
        .add_node(Node::new("relation", "hosted_on", "Service runs on host"))
        .await
        .unwrap();
    for src in [&doc, &kev] {
        c.add_edge(Edge {
            status: EdgeStatus::Confirmed,
            ..Edge::proposed(src, &hosted, &mac)
        })
        .await
        .unwrap();
    }
    let _ = (&sindri, &brokkr, &mimir);
    Arc::new(c)
}

#[tokio::test]
async fn symbolic_shared_targets_solves_d35_ip_uniqueness_deterministically() {
    let judge = Arc::new(ScriptedJudge::new(|_, _, _| MockReply::Noul(0.5)));
    let c = homelab_fixture(judge.clone()).await;

    // "No two services share a host" -> deterministic SQL refutation, 0 Kev calls!
    let plan = QueryPlan::SymbolicCheck {
        check: SymbolicKind::SharedTargets {
            rel_label: Some("hosted_on".into()),
            rel_description: None,
            directional: None,
            tag_threshold: None,
            auto_induce: false,
            expect_unique: true,
        },
        as_of: None, layers: None,
    };
    let res = execute_plan(&c, &plan, None).await.unwrap();
    assert_eq!(res.status, AskStatus::CounterexampleFound);
    assert_eq!(res.counterexamples.len(), 1);
    assert_eq!(res.counterexamples[0]["target_label"], "MacMini");
    assert_eq!(res.counterexamples[0]["sources"].as_array().unwrap().len(), 2);
    assert_eq!(judge.call_count(), 0, "symbolic SQL check with auto_induce=false must not call Kev");

    // Relation counts & missing relation
    let counts = execute_plan(
        &c,
        &QueryPlan::SymbolicCheck {
            check: SymbolicKind::RelationCounts {
                rel_label: Some("hosted_on".into()),
                rel_description: None,
                directional: None,
                tag_threshold: None,
                auto_induce: false,
            },
            as_of: None, layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(counts.status, AskStatus::Confident);
    assert_eq!(counts.data["relation_counts"][0]["edge_count"], 2);

    let missing = execute_plan(
        &c,
        &QueryPlan::SymbolicCheck {
            check: SymbolicKind::MissingRelation {
                kind: Some("entity".into()),
                rel_label: "hosted_on".into(),
                rel_description: None,
                directional: None,
                tag_threshold: None,
                auto_induce: false,
                outgoing: true,
                expect_none_missing: true,
            },
            as_of: None, layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(missing.status, AskStatus::CounterexampleFound);
    assert_eq!(missing.counterexamples.len(), 4); // MacMini, Sindri, Brokkr, Mimir lack outgoing hosted_on
}

#[tokio::test]
async fn symbolic_checks_auto_induce_and_reuse_relation_tags_end_to_end() {
    let judge = Arc::new(ScriptedJudge::new(|_qid, prompt, opts| {
        let low = prompt.to_lowercase();
        let keys = opts.unwrap_or(&[]);
        let choice = |winner: &str, p: f32| {
            let mut dist = Vec::new();
            for k in keys {
                dist.push((k.clone(), if k == winner { p } else { (1.0 - p) / 2.0 }));
            }
            MockReply::Choice(dist)
        };
        if low.contains("requested relation") {
            if low.contains("'benchmarked_on'") && low.contains("existing tag 'evaluation'") {
                return choice("forward", 0.94);
            }
            return choice("none", 0.96);
        }
        if low.contains("stands in 'evaluation'")
            && (low.contains("relation 'evaluated_on'") || low.contains("relation 'measured_by'")) {
                return choice("forward", 0.93);
            }
        choice("none", 0.96)
    }));

    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("tagask")
        .judge(judge.clone() as Arc<dyn Judge>)
        .build()
        .await
        .unwrap();

    let hippo = c.add_node(Node::new("topic", "HippoRAG", "Framework")).await.unwrap();
    let mem0 = c.add_node(Node::new("topic", "Mem0", "Framework")).await.unwrap();
    let hotpot = c.add_node(Node::new("topic", "HotpotQA", "Benchmark")).await.unwrap();
    let r_eval = c.relation("evaluated_on", "Evaluated on benchmark").await.unwrap();
    let r_meas = c.relation("measured_by", "Measured on benchmark").await.unwrap();
    c.add_edge(Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&hippo, &r_eval, &hotpot) }).await.unwrap();
    c.add_edge(Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&mem0, &r_meas, &hotpot) }).await.unwrap();

    // 1. First query induces "evaluation" on the fly and groups BOTH `evaluated_on` and `measured_by`!
    let p1: QueryPlan = serde_json::from_str(
        r#"{"kind":"symbolic_check","check":{"op":"shared_targets","rel_label":"evaluation","rel_description":"Subject is evaluated or measured on Object benchmark.","directional":true}}"#,
    )
    .unwrap();
    let r1 = execute_plan(&c, &p1, None).await.unwrap();
    assert_eq!(r1.status, AskStatus::Confident);
    assert_eq!(r1.data["resolved_tag"]["induced"], true);
    assert_eq!(r1.data["shared_targets"][0]["target_label"], "HotpotQA");
    assert_eq!(r1.data["shared_targets"][0]["sources"].as_array().unwrap().len(), 2);

    // 2. Second query with exact tag name "evaluation" pays 0 extra judge calls!
    let calls_after_first = judge.call_count();
    let p2: QueryPlan = serde_json::from_str(
        r#"{"kind":"symbolic_check","check":{"op":"relation_counts","rel_label":"evaluation"}}"#,
    )
    .unwrap();
    let r2 = execute_plan(&c, &p2, None).await.unwrap();
    assert_eq!(r2.status, AskStatus::Confident);
    assert_eq!(r2.data["resolved_tag"]["induced"], false);
    assert_eq!(r2.data["relation_counts"][0]["edge_count"], 2);
    assert_eq!(r2.data["relation_breakdown"].as_array().unwrap().len(), 2);
    assert_eq!(judge.call_count(), calls_after_first, "cached tag hit must pay 0 judge calls");

    // 3. Synonym query "benchmarked_on" matches existing "evaluation" via Step 2 (no duplicate tag!)
    let p3: QueryPlan = serde_json::from_str(
        r#"{"kind":"symbolic_check","check":{"op":"missing_relation","kind":"topic","rel_label":"benchmarked_on","outgoing":true}}"#,
    )
    .unwrap();
    let r3 = execute_plan(&c, &p3, None).await.unwrap();
    assert_eq!(r3.data["resolved_tag"]["induced"], false);
    assert_eq!(r3.data["resolved_tag"]["tag_label"], "evaluation");
    assert_eq!(r3.data["missing_nodes"].as_array().unwrap().len(), 1); // Only HotpotQA lacks outgoing evaluation
    assert_eq!(c.list_relation_tags().await.unwrap().len(), 1);
}

#[tokio::test]
async fn negated_claim_respects_open_world_vs_explicit_refutation_vs_counterexample() {
    let judge = Arc::new(ScriptedJudge::new(|qid, prompt, _| {
        if prompt.contains("Redis") {
            // Omitted from state: neither supported nor explicitly refuted -> open_world_unproven!
            MockReply::Noul(0.04)
        } else if prompt.contains("MySQL") {
            // Explicitly ruled out by PostgreSQL fact
            if qid == "positive" {
                MockReply::Noul(0.02)
            } else {
                MockReply::Noul(0.94)
            }
        } else if prompt.contains("PostgreSQL") {
            // Positive IS supported -> negation is REFUTED
            if qid == "positive" {
                MockReply::Noul(0.96)
            } else {
                MockReply::Noul(0.02)
            }
        } else {
            MockReply::Noul(0.5)
        }
    }));
    let c = homelab_fixture(judge).await;

    // 1. Omitted topic with matching entity ("Mimir runs Redis") -> MUST be open_world_unproven, NOT supported!
    let r_omitted = execute_plan(
        &c,
        &QueryPlan::NegatedClaim {
            positive_claim: "Mimir runs Redis".into(),
            as_of: None, layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(r_omitted.status, AskStatus::OpenWorldUnproven);

    // 2. Zero recall hits ("NonExistentBox runs Memcached") -> open_world_unproven without even calling Kev
    let r_zero = execute_plan(
        &c,
        &QueryPlan::NegatedClaim {
            positive_claim: "NonExistentBox runs Memcached".into(),
            as_of: None, layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(r_zero.status, AskStatus::OpenWorldUnproven);
    assert_eq!(r_zero.telemetry["judge_calls"], 0);

    // 3. Explicitly ruled out ("Mimir runs MySQL") -> negation is Supported
    let r_explicit = execute_plan(
        &c,
        &QueryPlan::NegatedClaim {
            positive_claim: "Mimir runs MySQL".into(),
            as_of: None, layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(r_explicit.status, AskStatus::Supported);

    // 4. Positive IS supported ("Mimir runs PostgreSQL") -> negation is Refuted with counterexample
    let r_refuted = execute_plan(
        &c,
        &QueryPlan::NegatedClaim {
            positive_claim: "Mimir runs PostgreSQL".into(),
            as_of: None, layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(r_refuted.status, AskStatus::Refuted);
    assert_eq!(r_refuted.counterexamples.len(), 1);
}

#[tokio::test]
async fn universal_check_and_counterexample_search_batch_via_c1() {
    let judge = Arc::new(ScriptedJudge::new(|_qid, prompt, _| {
        if prompt.contains("Sindri") || prompt.contains("Brokkr") {
            MockReply::Noul(0.95)
        } else if prompt.contains("Mimir") {
            MockReply::Noul(0.05)
        } else {
            MockReply::Noul(0.08)
        }
    }));
    let c = homelab_fixture(judge.clone()).await;

    // All "Development VM" nodes expose VS Code -> SupportedWithinKnownGraph (Sindri + Brokkr)
    let all_ok = execute_plan(
        &c,
        &QueryPlan::UniversalCheck {
            node_kind: Some("entity".into()),
            subject_query: Some("Development VM".into()),
            predicate_template: "{subject} exposes VS Code".into(),
            props: vec![],
            as_of: None, layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(all_ok.status, AskStatus::SupportedWithinKnownGraph);
    assert_eq!(all_ok.subject_checks.len(), 2);
    assert_eq!(judge.call_count(), 1, "C1 batch should judge both VMs in one Kev call");

    // All entities expose VS Code -> CounterexampleFound (Mimir, MacMini, Docling, Kev fail)
    let all_fail = execute_plan(
        &c,
        &QueryPlan::UniversalCheck {
            node_kind: Some("entity".into()),
            subject_query: None,
            predicate_template: "{subject} exposes VS Code".into(),
            props: vec![],
            as_of: None, layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(all_fail.status, AskStatus::CounterexampleFound);
    assert!(!all_fail.counterexamples.is_empty());

    // CounterexampleSearch: "Nothing exposes VS Code" -> CounterexampleFound (Sindri + Brokkr)
    let ce = execute_plan(
        &c,
        &QueryPlan::CounterexampleSearch {
            search_query: "VS Code".into(),
            predicate_template: "{subject} exposes VS Code".into(),
            as_of: None, layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(ce.status, AskStatus::CounterexampleFound);
    assert_eq!(ce.counterexamples.len(), 2);
}

#[tokio::test]
async fn full_four_stage_asker_pipeline_with_router_and_d6_narrator() {
    let judge = Arc::new(ScriptedJudge::new(|_, _, _| MockReply::Noul(0.03)));
    let c = homelab_fixture(judge).await;

    // Scripted router reply (wrapped in markdown fence to test fence tolerance) + D6 narrator reply
    let llm = Arc::new(MockLlm::new(vec![
        "```json\n{\"kind\":\"negated_claim\",\"positive_claim\":\"Mimir runs Redis\"}\n```",
        "In the homelab graph there is no evidence that Mimir runs Redis, and no explicit refutation is recorded; under an open-world graph this remains unproven.",
    ]));
    let asker = Asker::new(c, llm);

    let res = asker
        .ask(
            "Does Mimir not run Redis?",
            AskOpts {
                margin: None,
                tag_threshold: None,
                as_of: None, layers: None,
                narrate: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(res.status, AskStatus::OpenWorldUnproven);
    assert!(res.narration.as_deref().unwrap().contains("open-world"));

    // Guard check: router emitting a negated positive_claim is rejected by D35 validation
    assert!(parse_plan(r#"{"kind":"negated_claim","positive_claim":"Mimir does not run Redis"}"#).is_err());
}

#[tokio::test]
async fn choice_question_delegates_to_core_p2_reason_with() {
    let judge = Arc::new(ScriptedJudge::new(|_qid, _prompt, opts| {
        let keys = opts.unwrap();
        let mut dist = Vec::new();
        for (i, k) in keys.iter().enumerate() {
            dist.push((k.clone(), if i == 0 { 0.89 } else { 0.03 }));
        }
        MockReply::Choice(dist)
    }));
    let c = homelab_fixture(judge).await;

    let res = execute_plan(
        &c,
        &QueryPlan::ChoiceQuestion {
            query: "Which server runs PostgreSQL?".into(),
            node_kind: Some("entity".into()),
            funnel: Some(10),
            hops: Some(1),
            as_of: None, layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(res.status, AskStatus::Confident);
    assert!(!res.data["top_answers"].as_array().unwrap().is_empty());
    assert_eq!(res.telemetry["judge_calls"], 1);
}

#[tokio::test]
async fn disconnected_multi_entity_claim_scopes_state_to_subject_and_reports_connectivity() {
    let judge = ScriptedJudge::new(|_qid, _q, _choices| MockReply::Noul(0.08));
    let seen_states = judge.states_handle();

    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("papers")
        .judge(judge)
        .build()
        .await
        .unwrap();

    // Two disjoint papers: Paper 1 has GraphRAG + Leiden; Paper 2 has HippoRAG + Personalized PageRank.
    let s1 = c.add_source("file:///paper1.md", Some("text/markdown"), "GraphRAG uses Leiden.").await.unwrap();
    let s2 = c.add_source("file:///paper2.md", Some("text/markdown"), "HippoRAG uses Personalized PageRank.").await.unwrap();
    let gr = c.add_node(Node::new("entity", "GraphRAG", "Hierarchical community RAG.")).await.unwrap();
    let ld = c.add_node(Node::new("concept", "Leiden", "Community detection.")).await.unwrap();
    let hr = c.add_node(Node::new("entity", "HippoRAG", "Hippocampal RAG.")).await.unwrap();
    let ppr = c.add_node(Node::new("concept", "Personalized PageRank", "Graph ranking.")).await.unwrap();
    c.add_mention(&gr, &s1, 0, 20).await.unwrap();
    c.add_mention(&ld, &s1, 0, 20).await.unwrap();
    c.add_mention(&hr, &s2, 0, 36).await.unwrap();
    c.add_mention(&ppr, &s2, 0, 36).await.unwrap();

    let res = execute_plan(
        &c,
        &QueryPlan::NegatedClaim {
            positive_claim: "GraphRAG uses Personalized PageRank".into(),
            as_of: None, layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(res.status, AskStatus::OpenWorldUnproven);

    let states = seen_states.lock().unwrap();
    assert_eq!(states.len(), 1);
    let st = &states[0];
    assert_eq!(st["entity_connectivity"]["connected_in_graph"], false);
    assert_eq!(
        st["entity_connectivity"]["matched_entities"],
        serde_json::json!(["GraphRAG", "Personalized PageRank"])
    );
    // Ensure unrelated HippoRAG/PPR paper spans were NOT mixed into GraphRAG's state!
    let src_uris: Vec<&str> = st["sources"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["uri"].as_str())
        .collect();
    assert!(src_uris.iter().all(|u| *u == "file:///paper1.md"));
}

#[tokio::test]
async fn list_matching_follows_judge_guided_multihop_bridge_and_surfaces_matches_and_uncertain() {
    let judge = ScriptedJudge::new(|qid, prompt, _choices| {
        if qid.starts_with("f_") {
            // Frontier hop selection: approve Table 1 bridge, reject irrelevant Conversation Stats
            if prompt.contains("Table 1") {
                MockReply::Noul(0.93)
            } else {
                MockReply::Noul(0.05)
            }
        } else if prompt.contains("LOCOMO")
            && (prompt.contains("Mem0") || prompt.contains("LangMem") || prompt.contains("MemoryBank"))
        {
            MockReply::Noul(0.94)
        } else if prompt.contains("LOCOMO") && prompt.contains("ReadAgent") {
            MockReply::Noul(0.55) // BelowMargin -> must surface in `uncertain`!
        } else {
            MockReply::Noul(0.04)
        }
    });
    let seen_states = judge.states_handle();

    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("bench")
        .judge(judge)
        .build()
        .await
        .unwrap();

    // Build a 2-hop graph:
    //   Mem0 --[evaluated_on]--> LOCOMO benchmark  (1-hop direct)
    //   Table 1 (document) --[benchmarks_on]--> LOCOMO benchmark  (1-hop bridge)
    //   LangMem --[evaluated_in]--> Table 1        (2-hop via Table 1!)
    //   MemoryBank --[evaluated_in]--> Table 1     (2-hop via Table 1!)
    //   ReadAgent --[evaluated_in]--> Table 1      (2-hop uncertain!)
    //   Conversation Stats --[describes]--> LOCOMO benchmark (1-hop irrelevant branch)
    //   NoiseNode --[part_of]--> Conversation Stats (2-hop pruned!)
    let locomo = c.add_node(Node::new("topic", "LOCOMO benchmark", "Long-term conversational memory benchmark.")).await.unwrap();
    let mem0 = c.add_node(Node::new("topic", "Mem0", "Memory system for AI agents.")).await.unwrap();
    let table1 = c.add_node(Node::new("document", "Table 1", "LOCOMO evaluation comparison table across baselines.")).await.unwrap();
    let langmem = c.add_node(Node::new("topic", "LangMem", "Agent memory baseline.")).await.unwrap();
    let membank = c.add_node(Node::new("topic", "MemoryBank", "Memory system with forgetting curve.")).await.unwrap();
    let readagent = c.add_node(Node::new("topic", "ReadAgent", "Gist memory agent.")).await.unwrap();
    let stats = c.add_node(Node::new("claim", "Conversation Stats", "Each conversation has ~26,000 tokens.")).await.unwrap();
    let noise = c.add_node(Node::new("topic", "NoiseNode", "Unrelated token counter.")).await.unwrap();

    let r_eval = c.relation("evaluated_on", "System evaluated on benchmark").await.unwrap();
    let r_bench = c.relation("benchmarks_on", "Table reports results on benchmark").await.unwrap();
    let r_in = c.relation("evaluated_in", "System appears in evaluation table").await.unwrap();
    let r_desc = c.relation("describes", "Claim describes statistic of dataset").await.unwrap();
    let r_part = c.relation("part_of", "Component part of item").await.unwrap();

    for (s, r, d) in [
        (&mem0, &r_eval, &locomo),
        (&table1, &r_bench, &locomo),
        (&langmem, &r_in, &table1),
        (&membank, &r_in, &table1),
        (&readagent, &r_in, &table1),
        (&stats, &r_desc, &locomo),
        (&noise, &r_part, &stats),
    ] {
        let mut e = Edge::proposed(s, r, d);
        e.status = EdgeStatus::Confirmed;
        c.add_edge(e).await.unwrap();
    }

    // 1. Multi-answer query with max_hops=2 -> must follow Table 1 bridge, find 3 matches + 1 uncertain,
    //    exclude LOCOMO itself, and prune NoiseNode!
    let res = execute_plan(
        &c,
        &QueryPlan::ListMatching {
            search_query: "LOCOMO benchmark".into(),
            predicate_template: "{subject} was evaluated on LOCOMO benchmark".into(),
            node_kind: Some("topic".into()),
            props: vec![],
            max_candidates: Some(25),
            max_hops: Some(2),
            as_of: None, layers: None,
        },
        None,
    )
    .await
    .unwrap();

    assert_eq!(res.status, AskStatus::Confident);
    assert_eq!(res.data["hops_explored"], 2);
    assert_eq!(res.data["open_world_caveat"], true);
    let bridges = res.data["bridges_followed"].as_array().unwrap();
    assert!(
        bridges.iter().any(|b| b["label"] == "Table 1"),
        "expected Table 1 in bridges_followed, got: {bridges:?}"
    );
    let match_labels: Vec<&str> = res.data["matches"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["label"].as_str())
        .collect();
    assert!(match_labels.contains(&"Mem0"), "missing 1-hop Mem0: {match_labels:?}");
    assert!(match_labels.contains(&"LangMem"), "missing 2-hop LangMem: {match_labels:?}");
    assert!(match_labels.contains(&"MemoryBank"), "missing 2-hop MemoryBank: {match_labels:?}");
    assert!(!match_labels.contains(&"LOCOMO benchmark"), "anchor object must not be tested as subject");
    assert!(!match_labels.contains(&"NoiseNode"), "pruned branch NoiseNode must not match");

    let unc_labels: Vec<&str> = res.data["uncertain"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|u| u["label"].as_str())
        .collect();
    assert_eq!(unc_labels, vec!["ReadAgent"]);

    // Verify readable triples reached the final entailment state (no raw UUIDs in edge triples!)
    {
        let states = seen_states.lock().unwrap();
        assert_eq!(states.len(), 2, "expected 1 frontier call + 1 final entailment call");
        let final_edges = states[1]["edges"].as_array().unwrap();
        assert!(
            final_edges
                .iter()
                .any(|e| e["triple"].as_str().is_some_and(|t| t.contains("LangMem --[evaluated_in]--> Table 1"))),
            "2-hop priority bridge edge must be present as readable triple in final state: {final_edges:?}"
        );
    }

    // 2. D35 guard rejects negated predicate_template
    let bad = execute_plan(
        &c,
        &QueryPlan::ListMatching {
            search_query: "LOCOMO".into(),
            predicate_template: "{subject} was not evaluated on LOCOMO".into(),
            node_kind: None,
            props: vec![],
            max_candidates: None,
            max_hops: None,
            as_of: None, layers: None,
        },
        None,
    )
    .await;
    assert!(bad.is_err());

    // 3. 0 matches & 0 uncertain -> NoneRelevant with open-world caveat
    let none_res = execute_plan(
        &c,
        &QueryPlan::ListMatching {
            search_query: "NoiseNode".into(),
            predicate_template: "{subject} uses Quantum Annealing".into(),
            node_kind: Some("topic".into()),
            props: vec![],
            max_candidates: Some(10),
            max_hops: Some(1),
            as_of: None, layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(none_res.status, AskStatus::NoneRelevant);
    assert_eq!(none_res.data["open_world_caveat"], true);
}

#[tokio::test]
async fn bitemporal_as_of_routes_and_filters_past_vs_present_in_epistia_ask() {
    let judge = ScriptedJudge::new(|_qid, _prompt, _opts| MockReply::Noul(0.95));
    let seen_states = judge.states_handle();
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("temporal_ask")
        .judge(judge)
        .build()
        .await
        .unwrap();

    let svc = c.add_node(Node::new("topic", "PostgreSQL", "Primary DB")).await.unwrap();
    let oldbox = c.add_node(Node::new("topic", "OldBox", "Retired server")).await.unwrap();
    let mimir = c.add_node(Node::new("topic", "Mimir", "Current DB server")).await.unwrap();
    let rel = c.relation("runs_on", "Service runs on host").await.unwrap();

    let e_old = c
        .add_edge(
            Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&svc, &rel, &oldbox) }
                .valid_from("2024-01-01"),
        )
        .await
        .unwrap();
    let e_cur = c
        .add_edge(
            Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&svc, &rel, &mimir) }
                .valid_from("2025-06-01"),
        )
        .await
        .unwrap();
    c.supersede_edge(&e_old, &e_cur, Some("Migrated in June 2025")).await.unwrap();

    // Past point-in-time atomic claim: state must contain ONLY OldBox edge (not Mimir)
    let p_past: QueryPlan = serde_json::from_str(
        r#"{"kind":"atomic_claim","claim":"PostgreSQL runs on OldBox","as_of":"2025-03-01"}"#,
    )
    .unwrap();
    let r_past = execute_plan(&c, &p_past, None).await.unwrap();
    assert_eq!(r_past.status, AskStatus::Supported);

    // Current atomic claim (no as_of): state must contain ONLY Mimir edge (not OldBox)
    let p_now: QueryPlan = serde_json::from_str(
        r#"{"kind":"atomic_claim","claim":"PostgreSQL runs on Mimir"}"#,
    )
    .unwrap();
    let r_now = execute_plan(&c, &p_now, None).await.unwrap();
    assert_eq!(r_now.status, AskStatus::Supported);

    {
        let states = seen_states.lock().unwrap();
        assert_eq!(states.len(), 2);
        let past_triples: Vec<String> = states[0]["edges"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|e| e["triple"].as_str().map(String::from))
            .collect();
        let now_triples: Vec<String> = states[1]["edges"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|e| e["triple"].as_str().map(String::from))
            .collect();
        assert!(past_triples.iter().any(|t| t.contains("OldBox")), "expected OldBox at 2025-03-01: {past_triples:?}");
        assert!(!past_triples.iter().any(|t| t.contains("Mimir")), "Mimir must not appear at 2025-03-01: {past_triples:?}");
        assert!(now_triples.iter().any(|t| t.contains("Mimir")), "expected Mimir at now: {now_triples:?}");
        assert!(!now_triples.iter().any(|t| t.contains("OldBox")), "OldBox must not appear at now: {now_triples:?}");
    }

    // Invalid `as_of` timestamp is rejected up front by validate_plan
    assert!(parse_plan(r#"{"kind":"atomic_claim","claim":"PostgreSQL runs on Mimir","as_of":"not-a-date"}"#).is_err());

    // Stray `{object}` placeholder in `predicate_template` is rejected up front by validate_plan
    assert!(parse_plan(
        r#"{"kind":"list_matching","search_query":"PostgreSQL","predicate_template":"{subject} ran_on {object}"}"#
    )
    .is_err());
    assert!(parse_plan(
        r#"{"kind":"universal_check","predicate_template":"{subject} connects_to {target}"}"#
    )
    .is_err());
}

#[tokio::test]
async fn tentative_edges_mark_missing_relation_uncertain_and_cap_choice_confidence() {
    let judge = ScriptedJudge::new(|_qid, _q, opts| {
        if let Some(keys) = opts {
            // Select the tentative target strongly (p = 0.88) to verify weak-link cap
            let mut dist = Vec::new();
            for (i, k) in keys.iter().enumerate() {
                dist.push((k.clone(), if i == 0 { 0.88 } else { 0.04 }));
            }
            MockReply::Choice(dist)
        } else {
            MockReply::Noul(0.9)
        }
    });
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("research")
        .judge(judge)
        .build()
        .await
        .unwrap();

    let s1 = c.add_node(Node::new("entity", "SystemA", "Graph memory engine")).await.unwrap();
    let _s2 = c.add_node(Node::new("entity", "SystemB", "Vector engine")).await.unwrap();
    let neo = c.add_node(Node::new("entity", "Neo4j", "Graph database")).await.unwrap();
    let uses = c.relation("uses", "Uses backend component").await.unwrap();

    // SystemA has a tentative edge (p = 0.60) to Neo4j; SystemB has no edge at all.
    let e_tent = c.add_edge(Edge::proposed(&s1, &uses, &neo)).await.unwrap();
    c.store().set_edge_judgement("research", &e_tent, 0.60, "tentative").await.unwrap();

    // 1. Symbolic MissingRelation: SystemA is placed in `uncertain_nodes`, SystemB in `missing_nodes`
    let missing_res = execute_plan(
        &c,
        &QueryPlan::SymbolicCheck {
            check: SymbolicKind::MissingRelation {
                kind: Some("entity".into()),
                rel_label: "uses".into(),
                rel_description: None,
                directional: Some(true),
                tag_threshold: None,
                auto_induce: false,
                outgoing: true,
                expect_none_missing: false,
            },
            as_of: None, layers: None,
        },
        None,
    )
    .await
    .unwrap();
    let unc = missing_res.data["uncertain_nodes"].as_array().unwrap();
    assert_eq!(unc.len(), 1);
    assert_eq!(unc[0]["label"], "SystemA");
    assert_eq!(unc[0]["certainty"], "tentative");
    let miss = missing_res.data["missing_nodes"].as_array().unwrap();
    assert!(miss.iter().any(|n| n["label"] == "SystemB"));
    assert!(!miss.iter().any(|n| n["label"] == "SystemA"));

    // 2. ChoiceQuestion resting solely on the tentative edge (p=0.60) cannot return `Confident`
    let choice_res = execute_plan(
        &c,
        &QueryPlan::ChoiceQuestion {
            query: "SystemA Neo4j graph memory".into(),
            node_kind: Some("entity".into()),
            funnel: Some(5),
            hops: Some(1),
            as_of: None, layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(choice_res.status, AskStatus::Uncertain);
    assert_eq!(choice_res.data["certainty"], "tentative");
    let eff_p = choice_res.data["effective_probability"].as_f64().unwrap();
    assert!(eff_p <= 0.60 + 1e-4, "expected weak-link cap <= 0.60, got {eff_p}");
}

#[tokio::test]
async fn global_summary_plan_returns_no_evidence_before_build_and_ranks_summaries_after() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("gsum")
        .build()
        .await
        .unwrap();

    // Before summaries overlay exists -> honest NoEvidence
    let empty_res = execute_plan(
        &c,
        &QueryPlan::GlobalSummary {
            query: "what are the main themes?".into(),
            summary_layer: None,
            limit: Some(10),
            as_of: None,
            layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(empty_res.status, AskStatus::NoEvidence);
    assert_eq!(empty_res.data["total_summaries"], 0);

    // Populate `summaries` overlay layer with two `kind='summary'` nodes
    c.add_node(
        Node::new(
            "summary",
            "GraphRAG Community Retrieval",
            "Synthesizes Leiden community clustering and global map-reduce search.",
        )
        .layer("summaries"),
    )
    .await
    .unwrap();
    c.add_node(
        Node::new(
            "summary",
            "Bi-Temporal Fact Tracking",
            "Covers valid_from, valid_until, and supersession intervals for evolving facts.",
        )
        .layer("summaries"),
    )
    .await
    .unwrap();

    // GlobalSummary query matching "Leiden community" ranks GraphRAG first AND returns both
    let res = execute_plan(
        &c,
        &QueryPlan::GlobalSummary {
            query: "Leiden community clustering themes".into(),
            summary_layer: Some("summaries".into()),
            limit: Some(10),
            as_of: None,
            layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(res.status, AskStatus::Confident);
    assert_eq!(res.data["total_summaries"], 2);
    let sums = res.data["summaries"].as_array().unwrap();
    assert_eq!(sums.len(), 2);
    assert_eq!(sums[0]["title"], "GraphRAG Community Retrieval");
    assert_eq!(sums[0]["matched_query"], true);
}

#[tokio::test]
async fn global_summary_kev_gate_abstains_off_topic_flags_uncertain_and_ranks_relevant() {
    // ScriptedJudge simulates Kev scoring each summary's relevance to the user's question.
    let judge = ScriptedJudge::new(|_qid, q, _opts| {
        let low = q.to_ascii_lowercase();
        if low.contains("quantum") {
            MockReply::Noul(0.06) // off-topic -> abstain!
        } else if low.contains("borderline_topic") {
            MockReply::Noul(0.56) // within default margin 0.20 -> Uncertain!
        } else if low.contains("(\"graphrag") {
            MockReply::Noul(0.92) // strongly relevant summary title
        } else {
            MockReply::Noul(0.12) // irrelevant community filtered out
        }
    });

    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("gsum_kev")
        .judge(judge)
        .build()
        .await
        .unwrap();

    // Populate summaries layer with metadata footers (including faithfulness)
    let mut n1 = Node::new(
        "summary",
        "GraphRAG Community Retrieval",
        epistia::format_summary_body(
            "Synthesizes Leiden community clustering and global search.",
            0,
            1,
            45,
            80,
            Some(0.95),
            None,
            &["GraphRAG".into(), "Leiden".into()],
        ),
    )
    .layer("summaries");
    n1.confidence = 0.95;
    c.add_node(n1).await.unwrap();

    let mut n2 = Node::new(
        "summary",
        "Bi-Temporal Fact Tracking",
        epistia::format_summary_body(
            "Tracks valid_from, valid_until, and supersession intervals.",
            0,
            2,
            12,
            18,
            Some(0.90),
            None,
            &["BiTemporal".into()],
        ),
    )
    .layer("summaries");
    n2.confidence = 0.90;
    c.add_node(n2).await.unwrap();

    // 1. Off-topic question -> Kev abstains cleanly with NoneRelevant!
    let off = execute_plan(
        &c,
        &QueryPlan::GlobalSummary {
            query: "What does this corpus say about quantum computing?".into(),
            summary_layer: Some("summaries".into()),
            limit: Some(10),
            as_of: None,
            layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(off.status, AskStatus::NoneRelevant);
    assert_eq!(off.data["kev_verified"], true);
    assert_eq!(off.data["summaries"].as_array().unwrap().len(), 0);
    assert_eq!(off.data["rejected_off_topic"], 2);
    assert!(!off.decision_ids.is_empty(), "decision_id must be logged for Why this score?");

    // 2. Borderline question -> Uncertain!
    let unc = execute_plan(
        &c,
        &QueryPlan::GlobalSummary {
            query: "borderline_topic overview".into(),
            summary_layer: Some("summaries".into()),
            limit: Some(10),
            as_of: None,
            layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(unc.status, AskStatus::Uncertain);
    assert_eq!(unc.data["summaries"].as_array().unwrap().len(), 2);

    // 3. Relevant question -> Confident, filters out irrelevant community, preserves effective_p!
    let rel = execute_plan(
        &c,
        &QueryPlan::GlobalSummary {
            query: "How does GraphRAG cluster communities?".into(),
            summary_layer: Some("summaries".into()),
            limit: Some(10),
            as_of: None,
            layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(rel.status, AskStatus::Confident);
    let kept = rel.data["summaries"].as_array().unwrap();
    assert_eq!(kept.len(), 1, "irrelevant Bi-Temporal community must be filtered out");
    assert_eq!(kept[0]["title"], "GraphRAG Community Retrieval");
    assert_eq!(rel.data["rejected_off_topic"], 1);
    assert!(kept[0]["p_relevant"].as_f64().unwrap() > 0.90);
    assert!(kept[0]["effective_p"].as_f64().unwrap() > 0.85);
}

#[tokio::test]
async fn ask_query_nodes_excludes_soft_deleted_nodes_and_app_tables() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("clean_ask")
        .build()
        .await
        .unwrap();

    let active_id = c
        .add_node(Node::new("article", "Active Art", "Visible text").slug("art-ok"))
        .await
        .unwrap();
    let del_id = c
        .add_node(Node::new("article", "Deleted Art", "Hidden text").slug("art-del"))
        .await
        .unwrap();
    assert!(c.soft_delete_node(&del_id).await.unwrap());

    let app = c.app().unwrap();
    app.put_document(
        epistia::app::AppDocumentInput::new("article", "app-art")
            .title("App Document Should Never Appear In Graph"),
    )
    .await
    .unwrap();
    app.append_message("chat", "user", "App message", serde_json::json!({}))
        .await
        .unwrap();

    let res = execute_plan(
        &c,
        &QueryPlan::SymbolicCheck {
            check: SymbolicKind::QueryNodes {
                kinds: Some(vec!["article".into()]),
                layers: None,
                slug_prefix: None,
                props: vec![],
                include_body: false,
                order_by: Some("label_asc".into()),
                limit: Some(50),
                offset: Some(0),
            },
            as_of: None,
            layers: None,
        },
        None,
    )
    .await
    .unwrap();

    assert_eq!(res.status, AskStatus::Confident);
    assert_eq!(res.data["total_matching"], 1);
    assert_eq!(res.data["nodes"][0]["id"], active_id);
}

fn confirmed_edge(src: &str, rel: &str, dst: &str) -> Edge {
    let mut e = Edge::proposed(src, rel, dst);
    e.status = EdgeStatus::Confirmed;
    e
}

#[tokio::test]
async fn evidence_pack_fast_and_verified_with_verbatim_source_spans() {
    // 1. Fast mode works 100% offline (no judge, no embedder) + hydrates verbatim source_spans!
    let c = Epistia::builder().sqlite(":memory:").namespace("ev").build().await.unwrap();
    let payload = "Section 1: Service Alpha runs on PostgreSQL 17 with strict WAL archiving.\nSection 2: Service Beta caches sessions in Redis.";
    let src_id = c.add_source("file:///docs/infra.md", Some("text/markdown"), payload).await.unwrap();
    let alpha = c
        .add_node(
            Node::new("topic", "Service Alpha", "Primary transactional service backed by PostgreSQL 17")
                .slug("svc-alpha")
                .props(serde_json::json!({"tier": "critical", "active": true})),
        )
        .await
        .unwrap();
    let pg = c
        .add_node(Node::new("topic", "PostgreSQL 17", "Relational database with pgvector").slug("db-pg17"))
        .await
        .unwrap();
    let rel = c.relation("uses", "Subject uses Object").await.unwrap();
    let e_id = c
        .add_edge(confirmed_edge(&alpha, &rel, &pg))
        .await
        .unwrap();
    c.store().add_mention(&alpha, &src_id, 11, 72).await.unwrap();
    c.store()
        .upsert_edge_evidence(
            "ev",
            epistia::EdgeEvidenceInput {
                edge_id: e_id.clone(),
                source_id: src_id.clone(),
                section: Some("Section 1".into()),
                quote: Some("Service Alpha runs on PostgreSQL 17 with strict WAL archiving.".into()),
                note: None,
            },
        )
        .await
        .unwrap();

    let fast_res = execute_plan(
        &c,
        &QueryPlan::EvidencePack {
            query: "Service Alpha PostgreSQL".into(),
            mode: "fast".into(),
            node_kind: Some("topic".into()),
            props: vec![epistia_ask::PropCondition {
                path: "tier".into(),
                op: "eq".into(),
                value: Some(serde_json::json!("critical")),
            }],
            top_k: Some(5),
            hops: Some(1),
            max_edges: Some(20),
            include_source_spans: true,
            max_spans_per_item: Some(3),
            as_of: None,
            layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(fast_res.status, AskStatus::Confident);
    assert_eq!(fast_res.telemetry["judge_calls"], 0);
    assert_eq!(fast_res.data["seeds"].as_array().unwrap().len(), 1);
    assert_eq!(fast_res.data["seeds"][0]["id"], alpha);
    assert_eq!(fast_res.data["edges"].as_array().unwrap().len(), 1);
    assert!(
        fast_res.source_spans.iter().any(|s| s.quote.contains("strict WAL archiving")),
        "expected verbatim quote in source_spans, got: {:?}",
        fast_res.source_spans
    );

    // 2. Verified mode with ScriptedJudge: returns NoneRelevant when judge rejects all candidates
    let reject_judge = ScriptedJudge::new(|_, _, _| MockReply::Noul(0.05));
    let c2 = Epistia::builder()
        .sqlite(":memory:")
        .namespace("ev2")
        .judge(reject_judge)
        .build()
        .await
        .unwrap();
    c2.add_node(Node::new("topic", "Service Alpha", "Runs on PostgreSQL 17")).await.unwrap();
    let ver_res = execute_plan(
        &c2,
        &QueryPlan::EvidencePack {
            query: "Service Alpha".into(),
            mode: "verified".into(),
            node_kind: None,
            props: vec![],
            top_k: Some(5),
            hops: Some(0),
            max_edges: Some(10),
            include_source_spans: false,
            max_spans_per_item: None,
            as_of: None,
            layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(ver_res.status, AskStatus::NoneRelevant);
    assert_eq!(ver_res.telemetry["judge_calls"], 1);
}

#[tokio::test]
async fn symbolic_traverse_neighborhood_reachable_path_between_and_stop_layers() {
    let c = Epistia::builder().sqlite(":memory:").namespace("trav").build().await.unwrap();
    let a = c.add_node(Node::new("article", "Article 1", "Base text").slug("art-1").layer("base")).await.unwrap();
    let b = c.add_node(Node::new("concept", "Concept X", "Derived concept").slug("con-x").layer("concepts")).await.unwrap();
    let r = c.add_node(Node::new("rule", "Rule 1", "Executable rule").slug("rule-1").layer("rules")).await.unwrap();
    let t = c.add_node(Node::new("test", "Test 1", "Independent test").slug("test-1").layer("tests")).await.unwrap();

    let rel_def = c.relation("defines", "Defines").await.unwrap();
    let rel_imp = c.relation("implements", "Implements").await.unwrap();
    let rel_ver = c.relation("verified_by", "Verified by").await.unwrap();

    c.add_edge(confirmed_edge(&a, &rel_def, &b).layer("concepts").valid_from("2025-01-01")).await.unwrap();
    c.add_edge(confirmed_edge(&b, &rel_imp, &r).layer("rules").valid_from("2025-01-01")).await.unwrap();
    c.add_edge(confirmed_edge(&r, &rel_ver, &t).layer("tests").valid_from("2026-01-01")).await.unwrap();

    // 1. Reachable impact chain from art-1 across all layers as_of 2026-06-01 -> reaches all 4 nodes
    let reach = execute_plan(
        &c,
        &QueryPlan::SymbolicCheck {
            check: SymbolicKind::Traverse {
                mode: "reachable".into(),
                start_ids: vec![],
                start_slugs: vec!["art-1".into()],
                target_ids: vec![],
                target_slugs: vec![],
                direction: Some("out".into()),
                rel_labels: vec![],
                layers: None,
                stop_layers: vec![],
                max_hops: Some(4),
                max_nodes: Some(50),
                max_edges: Some(100),
                include_tentative: false,
            },
            as_of: Some("2026-06-01".into()),
            layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(reach.status, AskStatus::Confident);
    assert_eq!(reach.telemetry["judge_calls"], 0);
    assert_eq!(reach.data["nodes"].as_array().unwrap().len(), 4);

    // 2. Bi-temporal as_of 2025-06-01 -> edge to test-1 (valid_from 2026-01-01) is excluded!
    let reach_2025 = execute_plan(
        &c,
        &QueryPlan::SymbolicCheck {
            check: SymbolicKind::Traverse {
                mode: "reachable".into(),
                start_ids: vec![],
                start_slugs: vec!["art-1".into()],
                target_ids: vec![],
                target_slugs: vec![],
                direction: Some("out".into()),
                rel_labels: vec![],
                layers: None,
                stop_layers: vec![],
                max_hops: Some(4),
                max_nodes: Some(50),
                max_edges: Some(100),
                include_tentative: false,
            },
            as_of: Some("2025-06-01".into()),
            layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(reach_2025.data["nodes"].as_array().unwrap().len(), 3);

    // 3. stop_layers = ["rules"] records rule-1 but does not expand further to test-1
    let stopped = execute_plan(
        &c,
        &QueryPlan::SymbolicCheck {
            check: SymbolicKind::Traverse {
                mode: "reachable".into(),
                start_ids: vec![a.clone()],
                start_slugs: vec![],
                target_ids: vec![],
                target_slugs: vec![],
                direction: Some("out".into()),
                rel_labels: vec![],
                layers: None,
                stop_layers: vec!["rules".into()],
                max_hops: Some(5),
                max_nodes: Some(50),
                max_edges: Some(100),
                include_tentative: false,
            },
            as_of: None,
            layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(stopped.data["nodes"].as_array().unwrap().len(), 3);

    // 4. path_between art-1 -> test-1 returns exact 3-hop path
    let path_res = execute_plan(
        &c,
        &QueryPlan::SymbolicCheck {
            check: SymbolicKind::Traverse {
                mode: "path_between".into(),
                start_ids: vec![],
                start_slugs: vec!["art-1".into()],
                target_ids: vec![],
                target_slugs: vec!["test-1".into()],
                direction: Some("out".into()),
                rel_labels: vec![],
                layers: None,
                stop_layers: vec![],
                max_hops: Some(5),
                max_nodes: Some(50),
                max_edges: Some(100),
                include_tentative: false,
            },
            as_of: None,
            layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(path_res.status, AskStatus::Confident);
    assert_eq!(path_res.data["paths"][0]["length"], 3);
    assert_eq!(path_res.data["paths"][0]["node_ids"], serde_json::json!([a, b, r, t]));
}

#[tokio::test]
async fn cross_layer_contradictions_skips_non_exclusive_and_catches_real_conflict() {
    let judge = ScriptedJudge::new(|_, instr, _| {
        if instr.contains("30 days") && instr.contains("14 days") {
            MockReply::Noul(0.92)
        } else {
            MockReply::Noul(0.08)
        }
    });
    let c = Epistia::builder().sqlite(":memory:").namespace("clc").judge(judge).build().await.unwrap();
    let proc = c.add_node(Node::new("topic", "Refund Policy", "Customer refund rules").layer("base")).await.unwrap();
    let d14 = c.add_node(Node::new("topic", "14 days", "Statutory 14-day window").layer("base")).await.unwrap();
    let d30 = c.add_node(Node::new("topic", "30 days", "Draft 30-day window").layer("policy")).await.unwrap();
    let tool_a = c.add_node(Node::new("topic", "Tool A", "Tool A").layer("base")).await.unwrap();
    let tool_b = c.add_node(Node::new("topic", "Tool B", "Tool B").layer("policy")).await.unwrap();

    let rel_deadline = c.relation("has_deadline", "Exclusive deadline").await.unwrap();
    let rel_uses = c.relation("uses", "Non-exclusive uses").await.unwrap();

    // Exclusive relation conflict: base says 14 days, policy says 30 days
    c.add_edge(confirmed_edge(&proc, &rel_deadline, &d14).layer("base")).await.unwrap();
    c.add_edge(Edge::proposed(&proc, &rel_deadline, &d30).layer("policy")).await.unwrap();

    // Non-exclusive relation `uses`: must be skipped automatically when rel_labels is empty!
    c.add_edge(confirmed_edge(&proc, &rel_uses, &tool_a).layer("base")).await.unwrap();
    c.add_edge(confirmed_edge(&proc, &rel_uses, &tool_b).layer("policy")).await.unwrap();

    let res = execute_plan(
        &c,
        &QueryPlan::CrossLayerContradictions {
            source_layers: vec!["policy".into()],
            reference_layers: vec!["base".into()],
            rel_labels: vec![],
            focus_query: None,
            min_similarity: None,
            max_pairs: Some(20),
            include_proposed_source: true,
            record: true,
            as_of: None,
            layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(res.status, AskStatus::Conflicting);
    assert_eq!(res.data["checked_pairs"], 1, "non-exclusive `uses` pair must be filtered out");
    assert_eq!(res.data["conflicts"].as_array().unwrap().len(), 1);
    assert_eq!(res.data["recorded_count"], 1);
}

#[tokio::test]
async fn batch_atomic_claims_and_props_filters_and_check_invariants() {
    let judge = ScriptedJudge::new(|_, instr, _| {
        if instr.contains("PostgreSQL") || instr.contains("Alpha") {
            MockReply::Noul(0.91)
        } else {
            MockReply::Noul(0.08)
        }
    });
    let c = Epistia::builder().sqlite(":memory:").namespace("batch").judge(judge).build().await.unwrap();
    let src_id = c.add_source("file:///spec.md", None, "Alpha uses PostgreSQL 17. Beta uses SQLite.").await.unwrap();

    let alpha = c
        .add_node(
            Node::new("service", "Alpha", "Uses PostgreSQL 17")
                .layer("services")
                .props(serde_json::json!({"status": "approved", "owner": "core"})),
        )
        .await
        .unwrap();
    let beta = c
        .add_node(
            Node::new("service", "Beta", "Uses SQLite")
                .layer("services")
                .props(serde_json::json!({"status": "draft"})),
        )
        .await
        .unwrap();
    let pg = c.add_node(Node::new("db", "PostgreSQL 17", "Primary DB").layer("infra")).await.unwrap();
    let rel_uses = c.relation("uses", "Uses").await.unwrap();
    c.add_edge(confirmed_edge(&alpha, &rel_uses, &pg).layer("services")).await.unwrap();
    c.store().add_mention(&alpha, &src_id, 0, 25).await.unwrap();

    // 1. BatchAtomicClaims with include_source_spans: true
    let batch_res = epistia_ask::execute_plan_with_opts(
        &c,
        &QueryPlan::BatchAtomicClaims {
            claims: vec![
                epistia_ask::BatchClaimItem::Tagged {
                    id: "c1".into(),
                    claim: "Alpha uses PostgreSQL 17".into(),
                },
                epistia_ask::BatchClaimItem::Text("Beta uses Oracle".into()),
            ],
            concurrency: Some(2),
            as_of: None,
            layers: None,
        },
        &epistia_ask::ExecuteOpts {
            margin: None,
            include_source_spans: true,
            max_spans_per_item: Some(2),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(batch_res.status, AskStatus::CounterexampleFound);
    assert_eq!(batch_res.data["counts"]["supported"], 1);
    assert_eq!(batch_res.data["counts"]["refuted"], 1);
    assert_eq!(batch_res.data["claims"][0]["id"], "c1");
    assert!(!batch_res.source_spans.is_empty(), "expected hydrated source spans on BatchAtomicClaims");

    // 2. UniversalCheck with props filter (only status == "approved" -> checks only Alpha -> SupportedWithinKnownGraph)
    let univ_res = execute_plan(
        &c,
        &QueryPlan::UniversalCheck {
            node_kind: Some("service".into()),
            subject_query: None,
            predicate_template: "{subject} uses PostgreSQL 17".into(),
            props: vec![epistia_ask::PropCondition {
                path: "status".into(),
                op: "eq".into(),
                value: Some(serde_json::json!("approved")),
            }],
            as_of: None,
            layers: Some(vec!["services".into()]),
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(univ_res.status, AskStatus::SupportedWithinKnownGraph);
    assert_eq!(univ_res.subject_checks.len(), 1);
    assert_eq!(univ_res.subject_checks[0].label, "Alpha");

    // 3. SymbolicKind::CheckInvariants (0 LLM, 0 Judge):
    //    Rule 1: every service must have >=1 outgoing `uses` edge to `infra` -> Beta violates!
    //    Rule 2: every service must have prop `owner` exists -> Beta violates!
    let inv_res = execute_plan(
        &c,
        &QueryPlan::SymbolicCheck {
            check: SymbolicKind::CheckInvariants {
                rules: vec![
                    epistia_ask::InvariantRule {
                        id: "service_has_infra_db".into(),
                        description: Some("Every service must link to an infra node".into()),
                        kinds: Some(vec!["service".into()]),
                        layers: Some(vec!["services".into()]),
                        slug_prefix: None,
                        props: vec![],
                        require_relation: Some(epistia_ask::RelationRequirement {
                            rel_labels: vec!["uses".into()],
                            direction: Some("out".into()),
                            target_layers: Some(vec!["infra".into()]),
                            target_kinds: None,
                            min_count: 1,
                            max_count: None,
                            include_tentative: false,
                        }),
                        require_props: vec![],
                    },
                    epistia_ask::InvariantRule {
                        id: "service_has_owner".into(),
                        description: None,
                        kinds: Some(vec!["service".into()]),
                        layers: Some(vec!["services".into()]),
                        slug_prefix: None,
                        props: vec![],
                        require_relation: None,
                        require_props: vec![epistia_ask::PropCondition {
                            path: "owner".into(),
                            op: "exists".into(),
                            value: None,
                        }],
                    },
                ],
                max_violations_per_rule: Some(20),
            },
            as_of: None,
            layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(inv_res.status, AskStatus::CounterexampleFound);
    assert_eq!(inv_res.telemetry["judge_calls"], 0);
    assert_eq!(inv_res.data["rules_passed"], 0);
    assert_eq!(inv_res.data["total_violations"], 2);
    assert_eq!(inv_res.data["rules"][0]["violations"][0]["node_id"], beta);
    assert_eq!(inv_res.data["rules"][1]["violations"][0]["node_id"], beta);
}

#[tokio::test]
async fn evidence_pack_attaches_parent_and_sibling_context_for_document_parts() {
    let c = Epistia::builder().sqlite(":memory:").namespace("parts").build().await.unwrap();
    let ds = c
        .add_node(Node::new("dataset", "provincial_rates.csv", "12 provinces across 2018-2026"))
        .await
        .unwrap();
    let p1 = c
        .add_node(Node::new("record_group", "Groningen (PV)", "Rates for Groningen: 95.7"))
        .await
        .unwrap();
    let p2 = c
        .add_node(Node::new("record_group", "Gelderland (PV)", "Rates for Gelderland: 88.5"))
        .await
        .unwrap();
    let p3 = c
        .add_node(Node::new("record_group", "Limburg (PV)", "Rates for Limburg: 83.1 unique footnote"))
        .await
        .unwrap();
    let rel = c.relation("part_of", "Child belongs to parent dataset").await.unwrap();
    c.add_edge(confirmed_edge(&p1, &rel, &ds)).await.unwrap();
    c.add_edge(confirmed_edge(&p2, &rel, &ds)).await.unwrap();
    c.add_edge(confirmed_edge(&p3, &rel, &ds)).await.unwrap();

    let res = execute_plan(
        &c,
        &QueryPlan::EvidencePack {
            query: "Limburg unique footnote".into(),
            mode: "fast".into(),
            node_kind: Some("record_group".into()),
            props: vec![],
            top_k: Some(5),
            hops: Some(1),
            max_edges: Some(20),
            include_source_spans: false,
            max_spans_per_item: None,
            as_of: None,
            layers: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(res.status, AskStatus::Confident);
    let seed = &res.data["seeds"][0];
    assert_eq!(seed["label"], "Limburg (PV)");
    let pctx = &seed["parent_context"];
    assert_eq!(pctx["parent_id"], ds);
    assert_eq!(pctx["parent_label"], "provincial_rates.csv");
    assert_eq!(pctx["sibling_count"], 3);
    assert!(pctx["summary"].as_str().unwrap().contains("of 3 in dataset 'provincial_rates.csv'"));
    let others = pctx["other_siblings"].as_array().unwrap();
    assert_eq!(others.len(), 2);
}

#[tokio::test]
async fn evidence_pack_surfaces_unmaterialized_deferred_candidates_and_filters_out_of_scope() {
    let c = Epistia::builder().sqlite(":memory:").namespace("lazy_ep").build().await.unwrap();

    // 1. Eager base node (no materialization_state prop — standard eager workflow)
    let _eager_plain = c
        .add_node(Node::new(
            "article",
            "Standard Vehicle Tariff",
            "Standard vehicle tariff rules for passenger cars.",
        ))
        .await
        .unwrap();

    // 2. Deferred base node (borderline lazy candidate)
    let deferred_id = c
        .add_node(
            Node::new(
                "article",
                "Article 23a Camper Conversion",
                "Special tariff requirements for camper conversion vehicle registrations.",
            )
            .props(json!({
                "materialization_state": "deferred",
                "triage_tier": "deferred",
                "triage_source": "jev",
                "triage_p": 0.56,
                "triage_reason": "Borderline relevance within margin"
            })),
        )
        .await
        .unwrap();

    // 3. Out-of-scope base node (must be excluded by prop filter AND never surfaced)
    let out_id = c
        .add_node(
            Node::new(
                "article",
                "Article 99 Ship Tariff",
                "Special tariff rules for maritime camper ship registrations.",
            )
            .props(json!({
                "materialization_state": "out_of_scope",
                "triage_tier": "out_of_scope",
                "triage_source": "jev",
                "triage_p": 0.06,
                "triage_reason": "Out of scope maritime rules"
            })),
        )
        .await
        .unwrap();

    // A) Default ExecuteOpts (eager default): `unmaterialized_candidates` is omitted
    let plan_default = QueryPlan::EvidencePack {
        query: "camper tariff".into(),
        mode: "fast".into(),
        node_kind: None,
        props: vec![],
        top_k: Some(10),
        hops: Some(0),
        max_edges: Some(20),
        include_source_spans: false,
        max_spans_per_item: None,
        as_of: None,
        layers: Some(vec!["base".into(), "knowledge".into()]),
    };
    let res_default = execute_plan(&c, &plan_default, None).await.unwrap();
    assert_eq!(res_default.status, AskStatus::Confident);
    assert!(
        res_default.data.get("unmaterialized_candidates").is_none(),
        "default eager EvidencePack must not add unmaterialized_candidates unless opted in"
    );

    // B) Lazy-aware query with `surface_unmaterialized: true`, `include_node_props: true`,
    //    and `triage_tier != "out_of_scope"` (also verify `prop_filters` JSON alias & `not_in`).
    let plan_lazy: QueryPlan = serde_json::from_value(json!({
        "kind": "evidence_pack",
        "query": "tariff",
        "mode": "fast",
        "hops": 0,
        "layers": ["base", "knowledge"],
        "prop_filters": [
            { "path": "triage_tier", "op": "ne", "value": "out_of_scope" },
            { "path": "materialization_state", "op": "not_in", "value": ["out_of_scope"] }
        ]
    }))
    .unwrap();

    let res_lazy = epistia_ask::execute_plan_with_opts(
        &c,
        &plan_lazy,
        &epistia_ask::ExecuteOpts {
            include_node_props: true,
            surface_unmaterialized: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(res_lazy.status, AskStatus::Confident);

    // Verify `out_of_scope` node was excluded while plain node (without triage_tier prop) was kept!
    let seeds = res_lazy.data["seeds"].as_array().unwrap();
    assert!(
        !seeds.iter().any(|s| s["id"] == out_id),
        "out_of_scope node must be excluded by triage_tier != out_of_scope"
    );
    assert!(
        seeds.iter().any(|s| s["label"] == "Standard Vehicle Tariff"),
        "plain eager node without triage_tier prop must be preserved by ne / not_in"
    );

    // Verify `unmaterialized_candidates` surfaces ONLY the deferred node (NOT the plain eager node!)
    let cands = res_lazy.data["unmaterialized_candidates"].as_array().unwrap();
    assert_eq!(cands.len(), 1);
    assert_eq!(cands[0]["node_id"], deferred_id);
    assert_eq!(cands[0]["triage_tier"], "deferred");
    assert_eq!(cands[0]["materialization_state"], "deferred");
    assert_eq!(cands[0]["triage_reason"], "Borderline relevance within margin");

    // Verify `include_node_props: true` attached compact `materialization` summary on the deferred seed
    let def_seed = seeds.iter().find(|s| s["id"] == deferred_id).unwrap();
    assert_eq!(def_seed["materialization"]["triage_tier"], "deferred");
}
