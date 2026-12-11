//! Offline integration tests for TODO #4: Explicit `variant_of` / `alias_of` linking.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use epistia::judge::{
    state_sha256, Answer, AnswerValue, Gate, Judge, JudgeCaps, Judgement, QType, Questions,
    ReasonOpts, Usage,
};
use epistia::{
    Epistia, Edge, EdgeStatus, ExpandOpts, Node, PprOpts, VariantLinkOpts,
};
use serde_json::{json, Value};

struct MockVariantJudge {
    calls: Arc<Mutex<usize>>,
    prompts: Arc<Mutex<Vec<String>>>,
}

type MockVariantHandles = (MockVariantJudge, Arc<Mutex<usize>>, Arc<Mutex<Vec<String>>>);

impl MockVariantJudge {
    fn new() -> MockVariantHandles {
        let calls = Arc::new(Mutex::new(0));
        let prompts = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                calls: calls.clone(),
                prompts: prompts.clone(),
            },
            calls,
            prompts,
        )
    }
}

#[async_trait]
impl Judge for MockVariantJudge {
    fn model(&self) -> &str {
        "mock-variant-judge"
    }

    async fn caps(&self) -> epistia::Result<JudgeCaps> {
        Ok(JudgeCaps {
            max_choice: 10,
            min_choice: 2,
            max_score: 5,
            min_score: 2,
            max_state_bytes: 64 * 1024,
            max_batch: 20,
            max_questions: 16,
        })
    }

    async fn ask(
        &self,
        state: &Value,
        questions: &Questions,
        opts: &ReasonOpts,
    ) -> epistia::Result<Judgement> {
        *self.calls.lock().unwrap() += 1;
        let q_json = questions.to_json();
        let mut answers = BTreeMap::new();
        let mut raw_answers = serde_json::Map::new();

        if let Some(map) = q_json.as_object() {
            for (qid, qdef) in map {
                let instr = qdef["instructions"].as_str().unwrap_or("");
                self.prompts.lock().unwrap().push(instr.to_string());

                let (winner, p_win) = if instr.contains("'A-Mem (Xu et al., 2025)' (A)")
                    && instr.contains("'A-Mem' (B)")
                {
                    ("alias_of", 0.94f32)
                } else if instr.contains("'HippoRAG offline indexing phase' (A)") {
                    ("neither", 0.92f32)
                } else if instr.contains("'gpt-4o-mini-2024-07-18' (A)")
                    || instr.contains("'GPT-4o-mini' (A)")
                    || instr.contains("'Mem0g' (A)")
                    || instr.contains("'Llama-3.1-70B-Instruct' (A)")
                {
                    ("variant_of", 0.95f32)
                } else {
                    ("neither", 0.90f32)
                };

                let rem = (1.0 - p_win) / 2.0;
                let mut probs = BTreeMap::new();
                for opt in ["variant_of", "alias_of", "neither"] {
                    probs.insert(opt.to_string(), if opt == winner { p_win } else { rem });
                }
                let margin = p_win - rem;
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
                        value: AnswerValue::Choice(winner.to_string()),
                        probability: p_win,
                        margin,
                        gate,
                        confidence: p_win,
                        probabilities: probs,
                        legend: None,
                    },
                );
            }
        }

        Ok(Judgement {
            model: "mock-variant-judge".into(),
            answers,
            usage: Usage {
                input_tokens: 100,
                output_tokens: 20,
            },
            state_sha256: state_sha256(state),
            raw_request: "{}".into(),
            raw_response: Value::Object(raw_answers).to_string(),
            duration_ms: 5,
            retried: false,
            decision_id: None,
        })
    }
}

#[tokio::test]
async fn variant_linker_verifies_direct_parents_bridges_ppr_and_is_idempotent() {
    let (judge, calls, prompts) = MockVariantJudge::new();
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("variants_test")
        .judge(judge)
        .build()
        .await
        .unwrap();

    // Version hierarchy: gpt-4o-mini-2024-07-18 -> GPT-4o-mini -> GPT-4o
    let gpt4o = c.add_node(Node::new("topic", "GPT-4o", "OpenAI flagship multimodal LLM")).await.unwrap();
    let gpt4o_mini = c.add_node(Node::new("topic", "GPT-4o-mini", "Smaller fast GPT-4o model")).await.unwrap();
    let gpt4o_snap = c.add_node(Node::new("topic", "gpt-4o-mini-2024-07-18", "July 2024 snapshot of GPT-4o-mini")).await.unwrap();
    // Sibling that must NOT be linked to GPT-4o
    let _gpt35 = c.add_node(Node::new("topic", "GPT-3.5", "Older OpenAI model")).await.unwrap();
    // Prefix extension: Mem0g -> Mem0
    let mem0 = c.add_node(Node::new("topic", "Mem0", "Long-term conversational memory framework")).await.unwrap();
    let mem0g = c.add_node(Node::new("topic", "Mem0g", "Graph-memory extension of Mem0")).await.unwrap();
    // Alias: A-Mem (Xu et al., 2025) -> A-Mem
    let amem = c.add_node(Node::new("topic", "A-Mem", "Agentic memory system")).await.unwrap();
    let amem_cit = c.add_node(Node::new("topic", "A-Mem (Xu et al., 2025)", "Citation label for A-Mem")).await.unwrap();
    // False positive candidate (component/phase) that judge must reject as `neither`
    let hippo = c.add_node(Node::new("topic", "HippoRAG", "Neurobiologically inspired RAG framework")).await.unwrap();
    let _hippo_phase = c.add_node(Node::new("topic", "HippoRAG offline indexing phase", "Offline indexing stage of HippoRAG")).await.unwrap();

    // Two systems using different version nodes of GPT-4o-mini
    let sys_a = c.add_node(Node::new("topic", "SystemA", "Agent evaluated on snapshot")).await.unwrap();
    let sys_b = c.add_node(Node::new("topic", "SystemB", "Agent evaluated on base mini")).await.unwrap();
    let uses = c.relation("uses", "System uses language model").await.unwrap();
    c.add_edge(Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&sys_a, &uses, &gpt4o_snap) }).await.unwrap();
    c.add_edge(Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&sys_b, &uses, &gpt4o_mini) }).await.unwrap();

    // Before linking: 2-hop expand from GPT-4o-mini cannot reach SystemA (island!)
    let mut exp_opts = ExpandOpts::from(&[&gpt4o_mini]);
    exp_opts.hops = 2;
    exp_opts.bidirectional = true;
    let before = c.expand(exp_opts.clone()).await.unwrap();
    assert!(before.nodes.iter().any(|n| n.id == sys_b));
    assert!(!before.nodes.iter().any(|n| n.id == sys_a), "SystemA should not be reachable before variant linking");

    // Dry-run first: classifies candidates without creating edges
    let dry = c.link_entity_variants(&VariantLinkOpts { dry_run: true, ..Default::default() }).await.unwrap();
    assert!(dry.dry_run);
    assert_eq!(dry.variant_links_created, 3); // snap->mini, mini->4o, Mem0g->Mem0
    assert_eq!(dry.alias_links_created, 1);   // A-Mem (Xu et al., 2025)->A-Mem
    assert_eq!(dry.rejected_by_judge, 1);     // HippoRAG offline indexing phase->HippoRAG
    assert!(dry.links.iter().all(|l| !l.created && l.edge_id.is_none()));

    // Verify direct-parent transitive reduction: gpt-4o-mini-2024-07-18 -> GPT-4o must NOT have been asked!
    {
        let ps = prompts.lock().unwrap();
        assert!(
            !ps.iter().any(|p| p.contains("'gpt-4o-mini-2024-07-18' (A)") && p.contains("'GPT-4o' (B)")),
            "transitive shortcut snap->GPT-4o should have been reduced away: {ps:?}"
        );
        assert!(
            !ps.iter().any(|p| p.contains("GPT-3.5")),
            "sibling GPT-3.5 must not be paired with GPT-4o: {ps:?}"
        );
    }

    // Real run: creates confirmed variant_of & alias_of edges
    let calls_before = *calls.lock().unwrap();
    let rep = c.link_entity_variants(&VariantLinkOpts::default()).await.unwrap();
    assert!(!rep.dry_run);
    assert_eq!(rep.variant_links_created, 3);
    assert_eq!(rep.alias_links_created, 1);
    assert_eq!(rep.rejected_by_judge, 1);
    assert_eq!(*calls.lock().unwrap() - calls_before, 1, "all 5 candidates should fit in 1 C1-batched call");
    assert!(!rep.decision_ids.is_empty());

    // Confirm exact graph edges exist with correct direction (specific -> base)
    let ns = c.namespace();
    assert!(!c.store().edges_between(ns, &gpt4o_snap, &gpt4o_mini).await.unwrap().is_empty());
    assert!(!c.store().edges_between(ns, &gpt4o_mini, &gpt4o).await.unwrap().is_empty());
    assert!(c.store().edges_between(ns, &gpt4o_snap, &gpt4o).await.unwrap().is_empty(), "no redundant transitive shortcut");
    assert!(!c.store().edges_between(ns, &mem0g, &mem0).await.unwrap().is_empty());
    assert!(!c.store().edges_between(ns, &amem_cit, &amem).await.unwrap().is_empty());
    assert!(c.store().edges_between(ns, &hippo, &gpt4o).await.unwrap().is_empty());

    // After linking: 2-hop expand AND PPR from GPT-4o-mini reach BOTH SystemB AND SystemA!
    let after = c.expand(exp_opts).await.unwrap();
    assert!(after.nodes.iter().any(|n| n.id == sys_a), "SystemA must now be reachable via variant_of bridge");
    assert!(after.nodes.iter().any(|n| n.id == sys_b));

    let mut ppr_opts = PprOpts::from(&[&gpt4o_mini]);
    ppr_opts.top_k = 15;
    let ppr = c.ppr(ppr_opts).await.unwrap();
    assert!(ppr.hits.iter().any(|h| h.id == sys_a), "PPR must surface SystemA across variant_of");
    assert!(ppr.hits.iter().any(|h| h.id == sys_b));

    // Idempotency: focused run on already-linked gpt4o_snap does 0 judge calls & creates 0 new edges
    let calls_mid = *calls.lock().unwrap();
    let rep2 = c
        .link_entity_variants(&VariantLinkOpts {
            focus_node_ids: Some(vec![gpt4o_snap.clone()]),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(rep2.candidates_found, 0);
    assert_eq!(*calls.lock().unwrap(), calls_mid, "already-linked pair must not re-invoke judge");
}

#[tokio::test]
async fn variant_linker_is_degraded_safe_without_judge() {
    let c = Epistia::open(":memory:").unwrap();
    c.add_node(Node::new("topic", "GPT-4o-mini", "Base")).await.unwrap();
    c.add_node(Node::new("topic", "gpt-4o-mini-2024-07-18", "Snapshot")).await.unwrap();

    let rep = c.link_entity_variants(&VariantLinkOpts::default()).await.unwrap();
    assert!(rep.skipped_no_judge);
    assert_eq!(rep.variant_links_created, 0);
    assert_eq!(rep.alias_links_created, 0);
}
