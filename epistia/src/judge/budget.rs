//! Budget planner (C1 + C2 + D31): the funnel is mandatory and caps-derived.
//!
//! - state budget = discovered `max_state_bytes` minus a safety margin;
//!   the QUESTION schema counts against the same ceiling ("text and schema
//!   must not exceed 64 KiB" — nimble's 413 message), so both are checked.
//! - option counts are checked against the discovered per-model limits
//!   BEFORE the call — the funnel invariant holds by construction (§7).
//! - full subgraph pruning (rings, decay, `pruned[]`) lands in Phase 4
//!   (`reason.rs`); this module is its foundation.

use serde_json::Value;

use crate::error::{Error, Result};
use crate::graph::Subgraph;
use crate::judge::caps::JudgeCaps;
use crate::judge::questions::Questions;
use crate::model::Node;

/// Safety margin under the discovered ceiling (D31).
pub const SCHEMA_MARGIN_BYTES: usize = 4 * 1024;

pub fn state_budget(caps: &JudgeCaps) -> usize {
    caps.max_state_bytes.saturating_sub(SCHEMA_MARGIN_BYTES)
}

/// Candidates a funnel may pass to a choice question. P2/P5 reserve one slot
/// for `none` (D41), hence `max_choice − 1` there.
pub fn funnel_limit(caps: &JudgeCaps, reserve_none: bool) -> usize {
    let base = caps.max_choice as usize;
    if reserve_none {
        base.saturating_sub(1)
    } else {
        base
    }
}

pub fn check(state: &Value, questions: &Questions, caps: &JudgeCaps) -> Result<()> {
    check_with_budget(state, questions, caps, state_budget(caps))
}

pub fn check_with_budget(state: &Value, questions: &Questions, caps: &JudgeCaps, budget: usize) -> Result<()> {
    if questions.is_empty() {
        return Err(Error::Other("judge: no questions".into()));
    }
    let state_bytes = serde_json::to_string(state)
        .map_err(|e| Error::Other(format!("state serialization: {e}")))?
        .len();
    let total = state_bytes + questions.serialized_len();
    if total > budget {
        return Err(Error::StateTooLarge { bytes: total, budget });
    }
    let used = questions.max_choice_used();
    if used > caps.max_choice as usize {
        return Err(Error::TooManyOptions { got: used, max: caps.max_choice as usize });
    }
    let min_used = questions.min_choice_used();
    if min_used != usize::MAX && min_used < caps.min_choice as usize {
        return Err(Error::TooFewOptions { got: min_used, min: caps.min_choice as usize });
    }
    if caps.max_questions > 0 && questions.len() > caps.max_questions as usize {
        return Err(Error::TooManyQuestions { got: questions.len(), max: caps.max_questions as usize });
    }
    Ok(())
}

/// Edge metadata carried alongside a `PlannedState` for weak-link confidence propagation.
#[derive(Debug, Clone)]
pub struct PlannedEdgeMeta {
    pub id: String,
    pub src: String,
    pub dst: String,
    pub status: String,
    pub judge_p: Option<f32>,
    pub source_count: usize,
}

/// A budget-planned state (§8): query + seeds always included, expansion
/// rings nearest-first, lowest-value nodes dropped until under budget.
/// Everything dropped is reported — never hidden.
pub struct PlannedState {
    pub state: Value,
    pub pruned: Vec<String>,
    pub node_ids: Vec<String>,
    pub edge_ids: Vec<String>,
    pub edges_meta: Vec<PlannedEdgeMeta>,
}

/// Prune a subgraph into a state that fits `state_budget − question_bytes`.
/// Drop order: farthest ring first (depth descending); seeds (depth 0) are
/// never dropped. Edges touching a dropped node go with it. If the seeds
/// alone exceed the budget, that is an error — chunking is the caller's job.
pub fn plan_state(
    query: &str,
    sub: &Subgraph,
    nodes: &std::collections::HashMap<String, Node>,
    rels: &std::collections::HashMap<String, Node>,
    question_bytes: usize,
    caps: &JudgeCaps,
) -> Result<PlannedState> {
    let budget = state_budget(caps).saturating_sub(question_bytes);
    let mut included: Vec<String> = sub.nodes.iter().map(|n| n.id.clone()).collect();
    let mut pruned: Vec<String> = Vec::new();

    let build = |ids: &[String]| -> (Value, Vec<String>, Vec<PlannedEdgeMeta>) {
        let node_json: Vec<Value> = ids
            .iter()
            .filter_map(|id| nodes.get(id))
            .map(|n| serde_json::json!({"id": n.id, "label": n.label, "kind": n.kind, "body": n.body}))
            .collect();
        let mut edge_ids = Vec::new();
        let mut edges_meta = Vec::new();
        let edge_json: Vec<Value> = sub
            .edges
            .iter()
            .filter(|e| ids.contains(&e.src) && ids.contains(&e.dst))
            .map(|e| {
                edge_ids.push(e.id.clone());
                let certainty = e.certainty(crate::corroboration::DEFAULT_MIN_TENTATIVE_P);
                edges_meta.push(PlannedEdgeMeta {
                    id: e.id.clone(),
                    src: e.src.clone(),
                    dst: e.dst.clone(),
                    status: e.status.clone(),
                    judge_p: e.judge_p.map(|p| p as f32),
                    source_count: e.source_count,
                });
                let rel = rels.get(&e.rel_id);
                let mut obj = serde_json::json!({
                    "id": e.id, "src": e.src, "dst": e.dst,
                    "relation": {
                        "label": rel.map(|r| r.label.clone()).unwrap_or_default(),
                        "body": rel.map(|r| r.body.clone()).unwrap_or_default(),
                    },
                    "weight": e.weight,
                    "status": e.status,
                    "certainty": certainty,
                });
                if let Some(p) = e.judge_p {
                    obj["entailment_p"] = serde_json::json!((p * 1000.0).round() / 1000.0);
                }
                if e.source_count > 0 {
                    obj["sources"] = serde_json::json!(e.source_count);
                }
                if let Some(vf) = &e.valid_from {
                    obj["valid_from"] = serde_json::json!(vf);
                }
                if let Some(vu) = &e.valid_until {
                    obj["valid_until"] = serde_json::json!(vu);
                }
                obj
            })
            .collect();
        (
            serde_json::json!({"query": query, "nodes": node_json, "edges": edge_json}),
            edge_ids,
            edges_meta,
        )
    };

    let (mut state, mut edge_ids, mut edges_meta) = build(&included);
    let size = |s: &Value| s.to_string().len();
    if size(&state) <= budget {
        return Ok(PlannedState { state, pruned, node_ids: included, edge_ids, edges_meta });
    }
    // drop farthest-first; sub.nodes is depth-ordered, so iterate in reverse
    let droppable: Vec<String> = sub
        .nodes
        .iter()
        .rev()
        .filter(|n| n.depth > 0)
        .map(|n| n.id.clone())
        .collect();
    for id in droppable {
        included.retain(|x| *x != id);
        pruned.push(id);
        let (s, e, m) = build(&included);
        state = s;
        edge_ids = e;
        edges_meta = m;
        if size(&state) <= budget {
            return Ok(PlannedState { state, pruned, node_ids: included, edge_ids, edges_meta });
        }
    }
    Err(Error::StateTooLarge { bytes: size(&state), budget })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn caps() -> JudgeCaps {
        JudgeCaps {
            max_choice: 26, min_choice: 2, max_score: 10, min_score: 2,
            max_state_bytes: 64 * 1024, max_batch: 20, max_questions: 64,
        }
    }

    #[test]
    fn funnel_reserves_none_slot() {
        assert_eq!(funnel_limit(&caps(), true), 25);
        assert_eq!(funnel_limit(&caps(), false), 26);
    }

    #[test]
    fn option_ceiling_enforced_before_call() {
        let opts: Vec<(String, Option<String>)> =
            (0..27).map(|i| (format!("o{i}"), None)).collect();
        let q = Questions::new().choice_dyn("c", "pick", opts);
        let err = check(&json!("small state"), &q, &caps()).unwrap_err();
        assert!(matches!(err, Error::TooManyOptions { got: 27, max: 26 }));
    }

    #[test]
    fn state_budget_counts_questions_too() {
        let ok = Value::String("x".repeat(59 * 1024));
        let q = Questions::new().noul("n", "does it hold?");
        assert!(check(&ok, &q, &caps()).is_ok()); // 59 KiB + schema < 60 KiB budget
        let bigger = Value::String("x".repeat(61 * 1024));
        let err = check(&bigger, &q, &caps()).unwrap_err();
        assert!(matches!(err, Error::StateTooLarge { .. }));
    }

    #[test]
    fn question_ceiling_enforced_before_call() {
        let mut q = Questions::new();
        for i in 0..65 {
            q = q.noul(format!("q{i}"), "holds?");
        }
        let err = check(&json!("small state"), &q, &caps()).unwrap_err();
        assert!(matches!(err, Error::TooManyQuestions { got: 65, max: 64 }));
    }
}
