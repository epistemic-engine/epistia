//! Integration tests for core relation tagging & 4-step resolution/induction (TODO #2).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use epistia::judge::{Answer, AnswerValue, Gate, Judge, JudgeCaps, Judgement, QType, Question, Questions, ReasonOpts};
use epistia::{Epistia, Edge, EdgeStatus, ExpandOpts, Node, TagResolveOpts};
use serde_json::Value;

/// Deterministic mock judge that evaluates relation tag questions by inspecting question text.
struct TagMockJudge {
    calls: Arc<AtomicUsize>,
}

impl TagMockJudge {
    fn new() -> (Self, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        (Self { calls: calls.clone() }, calls)
    }
}

fn choice_ans(label: &str, p: f32) -> Answer {
    Answer {
        qtype: QType::Choice,
        value: AnswerValue::Choice(label.into()),
        probability: p,
        confidence: p,
        margin: p,
        gate: Gate::Accepted,
        probabilities: BTreeMap::new(),
        legend: None,
    }
}

#[async_trait]
impl Judge for TagMockJudge {
    fn model(&self) -> &str {
        "mock-tag-judge"
    }

    async fn caps(&self) -> epistia::Result<JudgeCaps> {
        Ok(JudgeCaps {
            max_choice: 255,
            min_choice: 1,
            max_score: 255,
            min_score: 1,
            max_state_bytes: 32_768,
            max_batch: 20,
            max_questions: 32,
        })
    }

    fn seed_caps(&self, _caps: JudgeCaps) {}

    async fn ask(
        &self,
        _state: &Value,
        questions: &Questions,
        _opts: &ReasonOpts,
    ) -> epistia::Result<Judgement> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut answers = BTreeMap::new();
        for (id, q) in questions.iter() {
            let prompt = match q {
                Question::Noul { instructions, .. } => instructions.as_str(),
                Question::Choice { instructions, .. } => instructions.as_str(),
                Question::Score { instructions, .. } => instructions.as_str(),
            };
            let text = prompt.to_lowercase();
            // Step 2: matching requested relation against existing tags
            if text.contains("requested relation") {
                if text.contains("'benchmarked_on'") && text.contains("existing tag 'evaluation'") {
                    answers.insert(id.clone(), choice_ans("forward", 0.94));
                    continue;
                }
                if text.contains("'contains'") && text.contains("existing tag 'part_of'") {
                    answers.insert(id.clone(), choice_ans("flipped", 0.93));
                    continue;
                }
                answers.insert(id.clone(), choice_ans("none", 0.95));
                continue;
            }

            // Step 3 / incremental catch-up: evaluating relations against a tag
            let choice = if text.contains("stands in 'evaluation'") {
                if text.contains("relation 'evaluated_on'")
                    || text.contains("relation 'measured_by'")
                    || text.contains("relation 'tested_on'")
                {
                    ("forward", 0.93)
                } else {
                    ("none", 0.95)
                }
            } else if text.contains("stands in 'part_of'") {
                if text.contains("relation 'part_of'") {
                    ("forward", 0.95)
                } else if text.contains("relation 'consists_of'") {
                    ("flipped", 0.92)
                } else {
                    ("none", 0.96)
                }
            } else {
                ("none", 0.97)
            };

            answers.insert(id.clone(), choice_ans(choice.0, choice.1));
        }

        Ok(Judgement {
            answers,
            state_sha256: "mock".into(),
            model: self.model().into(),
            raw_request: "{}".into(),
            raw_response: "{}".into(),
            decision_id: None,
            duration_ms: 1,
            usage: Default::default(),
            retried: false,
        })
    }
}

#[tokio::test]
async fn four_step_tag_resolution_induction_watermark_and_orientation_sql() {
    let (judge, calls) = TagMockJudge::new();
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("research")
        .judge(judge)
        .build()
        .await
        .unwrap();

    // Entities
    let hippo = c.add_node(Node::new("topic", "HippoRAG", "RAG framework")).await.unwrap();
    let mem0 = c.add_node(Node::new("topic", "Mem0", "Memory framework")).await.unwrap();
    let orphan = c.add_node(Node::new("topic", "OrphanSys", "Unbenchmarked system")).await.unwrap();
    let hotpot = c.add_node(Node::new("topic", "HotpotQA", "Multi-hop QA dataset")).await.unwrap();
    let ppr = c.add_node(Node::new("topic", "PPR", "Personalized PageRank")).await.unwrap();

    // Relations
    let r_eval = c.relation("evaluated_on", "Method is evaluated on dataset").await.unwrap();
    let r_meas = c.relation("measured_by", "Method performance is measured on dataset").await.unwrap();
    let r_part = c.relation("part_of", "Component is part of system").await.unwrap();
    let r_cons = c.relation("consists_of", "System consists of component").await.unwrap();

    // Confirmed edges
    c.add_edge(Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&hippo, &r_eval, &hotpot) }).await.unwrap();
    c.add_edge(Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&mem0, &r_meas, &hotpot) }).await.unwrap();
    c.add_edge(Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&ppr, &r_part, &hippo) }).await.unwrap();
    c.add_edge(Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&mem0, &r_cons, &ppr) }).await.unwrap();

    // 1. Persistence guard: unrelated relation query returns None and persists NO dead tag.
    let dead = c
        .resolve_or_induce_tag("quantum_entangled_with", &TagResolveOpts::default())
        .await
        .unwrap();
    assert!(dead.is_none());
    assert!(c.list_relation_tags().await.unwrap().is_empty());

    // 2. Step 3 on-the-fly induction: "evaluation" captures BOTH `evaluated_on` and `measured_by`!
    let eval_tag = c
        .resolve_or_induce_tag(
            "evaluation",
            &TagResolveOpts {
                description: Some("Subject method is evaluated or measured on Object benchmark.".into()),
                directional: Some(true),
                ..Default::default()
            },
        )
        .await
        .unwrap()
        .expect("evaluation tag induced");
    assert!(eval_tag.induced);
    assert!(!eval_tag.query_flipped);
    assert_eq!(eval_tag.matched_relations.len(), 2);

    // Tag-aware shared_targets groups HippoRAG (`evaluated_on`) AND Mem0 (`measured_by`) under HotpotQA!
    let shared = c
        .shared_targets_for_tag(&eval_tag.tag_id, &eval_tag.tag_label, false)
        .await
        .unwrap();
    assert_eq!(shared.len(), 1);
    assert_eq!(shared[0].target_label, "HotpotQA");
    assert_eq!(shared[0].sources.len(), 2);

    // Tag-aware missing_relation finds OrphanSys (and HotpotQA/PPR), NOT HippoRAG or Mem0!
    let missing = c
        .nodes_missing_relation_for_tag(Some("topic"), &eval_tag.tag_id, true, false)
        .await
        .unwrap();
    let missing_labels: Vec<&str> = missing.iter().map(|n| n.label.as_str()).collect();
    assert!(missing_labels.contains(&"OrphanSys"));
    assert!(!missing_labels.contains(&"HippoRAG"));
    assert!(!missing_labels.contains(&"Mem0"));

    // Tag-aware ExpandOpts::via("evaluation") traverses across `measured_by` from Mem0 to HotpotQA!
    let sub = c
        .expand(ExpandOpts::from(std::slice::from_ref(&mem0)).hops(1).via(&["evaluation"]))
        .await
        .unwrap();
    assert!(sub.nodes.iter().any(|n| n.id == hotpot));

    // 3. Step 1 exact reuse with 0 new relations pays ZERO extra judge calls!
    let before_calls = calls.load(Ordering::SeqCst);
    let reused_exact = c
        .resolve_or_induce_tag("evaluation", &TagResolveOpts::default())
        .await
        .unwrap()
        .expect("exact reuse");
    assert!(!reused_exact.induced);
    assert_eq!(reused_exact.newly_assigned, 0);
    assert_eq!(calls.load(Ordering::SeqCst), before_calls);

    // 4. Step 2 semantic/judge reuse: "benchmarked_on" reuses existing "evaluation" (forward), no duplicate tag!
    let reused_sem = c
        .resolve_or_induce_tag("benchmarked_on", &TagResolveOpts::default())
        .await
        .unwrap()
        .expect("reused existing evaluation tag");
    assert!(!reused_sem.induced);
    assert!(!reused_sem.query_flipped);
    assert_eq!(reused_sem.tag_id, eval_tag.tag_id);
    assert_eq!(c.list_relation_tags().await.unwrap().len(), 1);

    // 5. Incremental watermark catch-up: add a brand-new `tested_on` relation AFTER induction
    //    (ensure strictly later timestamp via sqlite millisecond clock or sleep 5ms)
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    let r_tested = c.relation("tested_on", "System is tested on dataset").await.unwrap();
    c.add_edge(Edge { status: EdgeStatus::Confirmed, ..Edge::proposed(&orphan, &r_tested, &hotpot) }).await.unwrap();

    let caught_up = c
        .resolve_or_induce_tag("evaluation", &TagResolveOpts::default())
        .await
        .unwrap()
        .expect("caught up");
    assert_eq!(caught_up.newly_assigned, 1);
    assert_eq!(caught_up.matched_relations.len(), 3);
    let shared3 = c
        .shared_targets_for_tag(&caught_up.tag_id, &caught_up.tag_label, false)
        .await
        .unwrap();
    assert_eq!(shared3[0].sources.len(), 3); // HippoRAG, Mem0, AND OrphanSys!

    // 6. Directional inverse handling: induce `part_of` (captures `part_of` forward + `consists_of` flipped),
    //    then query `"contains"` -> Step 2 matches `part_of` with `query_flipped = true`!
    let part_tag = c
        .resolve_or_induce_tag(
            "part_of",
            &TagResolveOpts {
                description: Some("Subject component is part of Object system.".into()),
                directional: Some(true),
                ..Default::default()
            },
        )
        .await
        .unwrap()
        .expect("part_of tag induced");
    assert!(part_tag.induced);
    assert_eq!(part_tag.matched_relations.len(), 2);

    let contains_res = c
        .resolve_or_induce_tag("contains", &TagResolveOpts::default())
        .await
        .unwrap()
        .expect("contains matched part_of flipped");
    assert!(!contains_res.induced);
    assert!(contains_res.query_flipped);
    assert_eq!(contains_res.tag_id, part_tag.tag_id);

    // Under `contains` (part_of with query_flipped=true):
    // - `PPR --[part_of]--> HippoRAG` flips to `HippoRAG --[contains]--> PPR`
    // - `Mem0 --[consists_of]--> PPR` (stored flipped vs part_of, double-flipped back to forward!) is `Mem0 --[contains]--> PPR`
    // Therefore BOTH HippoRAG and Mem0 share target PPR under `contains`!
    let shared_ppr = c
        .shared_targets_for_tag(&contains_res.tag_id, &contains_res.tag_label, contains_res.query_flipped)
        .await
        .unwrap();
    assert_eq!(shared_ppr.len(), 1);
    assert_eq!(shared_ppr[0].target_label, "PPR");
    assert_eq!(shared_ppr[0].sources.len(), 2);

    // And under `contains` outgoing=true ("which topics do NOT contain any component?"):
    // Neither HippoRAG nor Mem0 should be missing!
    let missing_contains = c
        .nodes_missing_relation_for_tag(Some("topic"), &contains_res.tag_id, true, contains_res.query_flipped)
        .await
        .unwrap();
    let mc_labels: Vec<&str> = missing_contains.iter().map(|n| n.label.as_str()).collect();
    assert!(!mc_labels.contains(&"HippoRAG"));
    assert!(!mc_labels.contains(&"Mem0"));
    assert!(mc_labels.contains(&"PPR"));
}
