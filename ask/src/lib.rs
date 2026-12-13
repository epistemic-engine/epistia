//! `epistia-ask` — optional neuro-symbolic question router above `epistia` core.
//!
//! Keeps `epistia` core 100% pure (zero generative LLM dependencies, strict D35
//! atomic positive claims toward Kev) while offering a reusable 4-stage query
//! pipeline for standalone apps, CLIs, bots, and MCP clients:
//!
//! 1. **Route / Decompose** (`plan::route_question`, local or cloud LLM) -> typed `QueryPlan`
//! 2. **Execute** (`execute::execute_plan`) -> pure `epistia` SQL checks + atomic Kev calls
//! 3. **Aggregate** (pure Rust, 0 LLM) -> honest epistemic `AskStatus` (incl. `open_world_unproven`,
//!    `supported_within_known_graph`, `counterexample_found`)
//! 4. **Optional Narrate** (`narrate::narrate`, D6-separated) -> natural language without altering verdict.

pub mod execute;
mod extensions;
pub mod llm;
pub mod narrate;
pub mod plan;
pub mod spans;

pub use execute::{execute_plan, execute_plan_with_opts, AskResult, AskStatus, ExecuteOpts, SubjectVerdict};
pub use llm::{
    build_llm, is_llm_fallback_eligible, FallbackLlm, Llm, LlmConfig, OpenAiCompatLlm,
    DEFAULT_LLM_MODEL, DEFAULT_LLM_URL,
};
pub use narrate::{
    evaluate_synthesis_gate, motivate_score, narrate, synthesize_grounded_answer, SynthesisOpts,
    SynthesisResult,
};
pub use plan::{
    parse_plan, route_question, validate_plan, BatchClaimItem, InvariantRule, PropCondition,
    QueryPlan, RelationRequirement, SymbolicKind,
};
pub use spans::SourceCitation;

use std::sync::Arc;

use epistia::Epistia;

#[derive(Debug, Clone, Default)]
pub struct AskOpts {
    /// Override decision margin (default: `epistia.default_margin()`).
    pub margin: Option<f32>,
    /// Override judge probability threshold for relation tag assignment/induction (default: 0.85).
    pub tag_threshold: Option<f32>,
    /// Optional ISO-8601 point-in-time timestamp (`as_of`) for bi-temporal queries.
    pub as_of: Option<String>,
    /// Optional ISO-8601 transaction/system timestamp (`known_at`, Schema v10) reconstructing what the system knew at `known_at`.
    pub known_at: Option<String>,
    /// Optional overlay layer filter (`None` = all layers in namespace).
    pub layers: Option<Vec<String>>,
    /// When true, run the optional D6 narrator over the finalized `AskResult`.
    pub narrate: bool,
    /// When true, run decision-gated grounded answer synthesis (`synthesize_grounded_answer`)
    /// after verifying the epistemic gate (0 generator-LLM calls on abstention).
    pub synthesize_answer: bool,
    /// When true alongside `synthesize_answer`, allow tentative/uncertain evidence packs to
    /// synthesize an answer with an explicit uncertainty caveat (default `false`).
    pub allow_tentative_synthesis: bool,
    /// When true, attach verbatim source citations (`source_spans`) hydrated from `edge_evidence` and `mention`+`source`.
    pub include_source_spans: bool,
    /// Maximum source citations attached per referenced node/edge (default `3`, max `20`).
    pub max_spans_per_item: Option<usize>,
    /// When true, include compact node `props` / materialization metadata on returned items (default `false`).
    pub include_node_props: bool,
    /// When true, surface strong recalled `deferred`/`pending` base-layer hits as
    /// `data.unmaterialized_candidates` in `EvidencePack` results (default `false`).
    pub surface_unmaterialized: bool,
}

/// Apply optional CLI/caller overrides (`tag_threshold`, `as_of`) to a `QueryPlan`
/// when not already explicitly set in the plan.
pub fn apply_tag_threshold(plan: &mut QueryPlan, tag_threshold: Option<f32>) {
    let Some(t) = tag_threshold else { return };
    if let QueryPlan::SymbolicCheck { check, .. } = plan {
        match check {
            SymbolicKind::SharedTargets { tag_threshold: slot, .. }
            | SymbolicKind::RelationCounts { tag_threshold: slot, .. }
            | SymbolicKind::MissingRelation { tag_threshold: slot, .. } => {
                if slot.is_none() {
                    *slot = Some(t);
                }
            }
            SymbolicKind::QueryNodes { .. }
            | SymbolicKind::QueryEdges { .. }
            | SymbolicKind::Traverse { .. }
            | SymbolicKind::CheckInvariants { .. } => {}
        }
    }
}

/// Apply both `tag_threshold` and `as_of` overrides onto `plan` if not already set.
pub fn apply_plan_overrides(
    plan: &mut QueryPlan,
    tag_threshold: Option<f32>,
    as_of: Option<String>,
) {
    apply_tag_threshold(plan, tag_threshold);
    plan.set_as_of_if_unset(as_of);
}

/// High-level facade combining a `Epistia` graph handle with a configurable `Llm` router.
pub struct Asker {
    epistia: Arc<Epistia>,
    llm: Arc<dyn Llm>,
}

impl Asker {
    pub fn new(epistia: Arc<Epistia>, llm: Arc<dyn Llm>) -> Self {
        Self { epistia, llm }
    }

    pub fn from_config(epistia: Arc<Epistia>, cfg: LlmConfig) -> Result<Self, String> {
        let llm = OpenAiCompatLlm::new(cfg)?;
        Ok(Self::new(epistia, Arc::new(llm)))
    }

    pub fn llm_model(&self) -> &str {
        self.llm.model()
    }

    /// Full 4-stage pipeline: route question -> execute plan on core -> deterministic aggregate -> optional narrate.
    pub async fn ask(&self, question: &str, opts: AskOpts) -> Result<AskResult, String> {
        let mut plan = route_question(&self.epistia, self.llm.as_ref(), question).await?;
        apply_plan_overrides(&mut plan, opts.tag_threshold, opts.as_of);
        plan.set_layers_if_unset(opts.layers);
        let exec_opts = ExecuteOpts {
            margin: opts.margin,
            known_at: opts.known_at,
            include_source_spans: opts.include_source_spans,
            max_spans_per_item: opts.max_spans_per_item,
            include_node_props: opts.include_node_props,
            surface_unmaterialized: opts.surface_unmaterialized,
        };
        let mut res = execute_plan_with_opts(&self.epistia, &plan, &exec_opts).await?;
        if opts.synthesize_answer {
            let syn = synthesize_grounded_answer(
                self.llm.as_ref(),
                question,
                &res,
                SynthesisOpts {
                    allow_tentative: opts.allow_tentative_synthesis,
                },
            )
            .await?;
            res.data["synthesis_gated"] = serde_json::json!(syn.gated_out);
            res.data["synthesis_tentative"] = serde_json::json!(syn.tentative);
            res.data["synthesis_gate_reason"] = serde_json::json!(syn.gate_reason);
            if let Some(ans) = syn.answer {
                res.data["synthesized_answer"] = serde_json::json!(ans);
                if res.narration.is_none() {
                    res.narration = Some(ans);
                }
            } else {
                res.data["synthesized_answer"] = serde_json::Value::Null;
            }
        } else if opts.narrate {
            res.narration = Some(narrate(self.llm.as_ref(), question, &res).await?);
        }
        Ok(res)
    }
}
