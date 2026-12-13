//! MCP tool definitions and handlers over `epistia::Epistia`.
//!
//! Epistemic discipline (Owner principle, 2026-11-29):
//! - Never fabricate certainty when evidence is split (e.g. 50/50) or below margin.
//! - Surface probabilities, margins, contradictions, and pruned context plainly.
//! - Provide structured, inspectable reasons for uncertainty on request
//!   (`epistia_explain_uncertainty`).

use std::collections::{HashMap, HashSet, VecDeque};

use epistia::{
    AnswerValue, Epistia, Edge, EdgeStatus, Gate, HitSource, JudgeCallStats, LayerMeta, Node,
    NodeUpdate, PprOpts, ReasonOpts, RecallOpts, DEFAULT_LAYER,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::harness::{compact_tool_output, tool_briefing, tool_ingest, tool_state};
use crate::progress::{report_progress, ProgressSink};
use crate::state::McpState;

const CLAIM_SPAN_MARGIN_CHARS: usize = 250;
const MAX_CLAIM_SPAN_CHARS: usize = 1600;

fn truncate_span(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &s[..end])
}

pub fn tool_definitions() -> Value {
    let mut tools = json!([
        {
            "name": "epistia_recall",
            "description": "Search the Epistia knowledge graph (hybrid RRF, BM25 text, semantic, or HippoRAG-style multi-hop Personalized PageRank `ppr` with local Node Specificity) and optionally pull bidirectional 1-2 hop context around top hits, including edge statuses, provenance mentions, and recorded contradictions. Note: RRF and PPR scores are rank/random-walk scores, not judge-calibrated probabilities (D38).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Natural-language query or keywords" },
                    "mode": { "type": "string", "enum": ["hybrid", "text", "semantic", "ppr"], "description": "Search mode (default: hybrid when embedder configured, else text; `ppr` runs multi-hop Personalized PageRank with Node Specificity to surface bridging entities)" },
                    "kind": { "type": "string", "description": "Optional structural node kind filter (minimal roles: topic, claim, document; legacy entity/concept/fact/event also supported, plus metanodes relation, label)" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 10 },
                    "hops": { "type": "integer", "minimum": 0, "maximum": 3, "default": 1, "description": "Bidirectional context hops around top hits (0 = hits only)" },
                    "include_proposed": { "type": "boolean", "default": true, "description": "Include proposed (unconfirmed) edges in neighborhood context" },
                    "include_superseded": { "type": "boolean", "default": false, "description": "Include superseded/expired historical edges in neighborhood context (default: false)" },
                    "as_of": { "type": "string", "description": "Optional ISO-8601 point-in-time timestamp (e.g. '2025-03-01') for bi-temporal graph retrieval; includes confirmed and later-superseded edges valid at `as_of`" },
                    "known_at": { "type": "string", "description": "Optional ISO-8601 transaction/system timestamp (Schema v10) reconstructing what the system knew at `known_at` (via `node_version`, `edge_history`, and alias timestamps)" },
                    "layers": { "type": "array", "items": { "type": "string" }, "description": "Optional overlay layer filter (e.g. ['base', 'concepts']); omit to search across all layers in the namespace" }
                },
                "required": ["query"]
            }
        },
        {
            "name": "epistia_remember",
            "description": "Store operational memory into Epistia via TWO modes: (1) Structured mode (`nodes` + optional `edges`, 0 extra LLM calls): performs two-stage semantic entity deduplication (deterministic tiers + optional judge borderline entity verification when `verify=true`), multi-source relation synonym corroboration, extended contradiction checks (`same_pair` AND `same_src_rel`, e.g. service moved from Host A to Host B), and returns honest `related_existing_nodes` suggestions (never invents cosine edges). (2) Free-text note mode (`text`): pulls 3-track existing graph context + `reference_date` (default today), extracts grounded entities & named relations via the configured LLM, deduplicates, corroborates, and runs entailment + contradiction verification automatically (conflicts are recorded as contradictions for explicit `epistia_resolve`, never silently overwritten).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": { "type": "string", "description": "Free-text memory note mode (alternative to `nodes`/`edges`): automatically pulls existing graph context, extracts grounded nodes & named relations via configured LLM, deduplicates, corroborates, and runs entailment and contradiction verification." },
                    "reference_date": { "type": "string", "description": "Optional ISO-8601 date (`YYYY-MM-DD`) for `text` mode to anchor relative time phrases like 'starting today' onto `valid_from` (default: today UTC)" },
                    "layer": { "type": "string", "default": "base", "description": "Optional default overlay layer for newly created nodes and edges (default: 'base'). Cross-layer edges from a writable layer into other/read-only layers are supported." },
                    "nodes": {
                        "type": "array",
                        "description": "Structured mode: content nodes to store or reuse (minimal structural kinds: topic|claim|document; legacy entity|concept|fact|event also accepted)",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": { "type": "string" },
                                "label": { "type": "string" },
                                "body": { "type": "string" },
                                "layer": { "type": "string", "description": "Optional per-node layer override" },
                                "props": { "type": "object", "description": "Optional structured domain metadata JSON object ({...}), stored outside FTS5 and embeddings" }
                            },
                            "required": ["kind", "label", "body"]
                        }
                    },
                    "edges": {
                        "type": "array",
                        "description": "Structured mode: optional proposed directed relations referencing labels in `nodes` or existing nodes in the namespace. Keep `rel_body` generic to the relation type and put edge-specific details in `note`.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "src": { "type": "string" },
                                "rel_label": { "type": "string", "description": "Short generic relation type (e.g. hosted_on, uses_judge, enforces_policy)" },
                                "rel_body": { "type": "string", "description": "Optional general meaning of the relation type (reused across edges sharing the same rel_label + rel_body; defaults to existing relation type or rel_label)" },
                                "note": { "type": "string", "description": "Optional edge-specific detail or qualification stored on edge.evidence.note (never shared with other edges)" },
                                "valid_from": { "type": "string", "description": "Optional ISO-8601 real-world validity start (e.g. '2025-06-01'); omit/null if unbounded" },
                                "valid_until": { "type": "string", "description": "Optional ISO-8601 real-world validity exclusive end (e.g. '2026-01-01'); omit/null if still valid" },
                                "layer": { "type": "string", "description": "Optional per-edge layer override" },
                                "props": { "type": "object", "description": "Optional structured JSON-object qualifiers (e.g. scope, dataset, metric, condition) stored in edge.props (Schema v10)" },
                                "dst": { "type": "string" }
                            },
                            "required": ["src", "rel_label", "dst"]
                        }
                    },
                    "source_uri": { "type": "string", "default": "mcp://session", "description": "Provenance URI for this observation (e.g. mcp://session/2026-12-06/topic or file path)" },
                    "source_text": { "type": "string", "description": "Optional supporting quote or session context stored in `source.payload` for source-grounded entailment" },
                    "semantic_dedup": { "type": "boolean", "default": true, "description": "Enable semantic entity deduplication against existing nodes (default: true; set false for strict exact-label matching only)" },
                    "verify": { "type": "boolean", "description": "Run edge entailment + extended contradiction checks (`same_pair` + `same_src_rel`) and borderline entity dedup when a judge is configured (default: false for structured `nodes`/`edges`, true for free-text `text` mode)" },
                    "link_variants": { "type": "boolean", "description": "Run focused `variant_of`/`alias_of` linking on newly created nodes when a judge is configured (default: false for structured mode, true for `text` mode)" }
                }
            }
        },
        {
            "name": "epistia_check_claim",
            "description": "Verify an atomic positive claim against the existing confirmed Epistia graph and its verbatim source-text spans using the configured decision judge. Reflects true epistemic certainty: returns 'supported', 'refuted', 'uncertain' (below margin), 'conflicting' (only when an open contradiction directly conflicts with the claim, judged in the same pass), or 'no_evidence'. Unrelated neighborhood contradictions are returned separately under related_contradictions. Quantified or negated claims are refused (use epistia_ask with negated_claim/universal_check instead).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "claim": { "type": "string", "description": "Atomic positive statement to check (no quantifiers/negations like 'no', 'all', 'never', 'not')" },
                    "hops": { "type": "integer", "minimum": 0, "maximum": 3, "default": 1 },
                    "margin": { "type": "number", "minimum": 0.0, "maximum": 0.5, "default": 0.2 },
                    "as_of": { "type": "string", "description": "Optional ISO-8601 point-in-time timestamp (e.g. '2025-03-01') to evaluate the claim against the graph as of that date" },
                    "known_at": { "type": "string", "description": "Optional ISO-8601 transaction/system timestamp (Schema v10) reconstructing what the system knew at `known_at`" },
                    "layers": { "type": "array", "items": { "type": "string" }, "description": "Optional overlay layer filter (omit for all layers)" }
                },
                "required": ["claim"]
            }
        },
        {
            "name": "epistia_reason",
            "description": "Ask a singular / single-winner choice question over the Epistia graph via calibrated choice selection (softmax over candidate options plus an explicit `none` abstention slot). Always returns up to top_k (default 3) substantive top_answers with full node details and probabilities (filtered by min_probability floor, default 0.05) alongside explicit p_none, runner-up margin, gate status, pruned nodes, and decision_id. For plural / multi-answer questions ('which systems use X?', 'list all Y that Z'), use `epistia_ask` with `plan: {\"kind\":\"list_matching\", ...}` instead.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Question to answer from the graph" },
                    "kind": { "type": "string", "description": "Optional structural role filter (e.g. 'topic' to focus on subjects/systems/tools/datasets/concepts while skipping verbose claims; matches topic/entity/concept/event together)" },
                    "funnel": { "type": "integer", "minimum": 1, "maximum": 100, "default": 25 },
                    "hops": { "type": "integer", "minimum": 1, "maximum": 4, "default": 1 },
                    "margin": { "type": "number", "minimum": 0.0, "maximum": 0.5, "default": 0.2 },
                    "top_k": { "type": "integer", "minimum": 1, "maximum": 10, "default": 3, "description": "Maximum number of top substantive answers to return with full node details (default 3)" },
                    "min_probability": { "type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.05, "description": "Noise floor below which trailing candidates are omitted from top_answers (default 0.05)" },
                    "as_of": { "type": "string", "description": "Optional ISO-8601 point-in-time timestamp (e.g. '2025-03-01') for bi-temporal reasoning" },
                    "known_at": { "type": "string", "description": "Optional ISO-8601 transaction/system timestamp (Schema v10) reconstructing what the system knew at `known_at`" },
                    "layers": { "type": "array", "items": { "type": "string" }, "description": "Optional overlay layer filter (omit for all layers)" }
                },
                "required": ["query"]
            }
        },
        {
            "name": "epistia_explain_uncertainty",
            "description": "Motivate WHY uncertainty exists for a decision, edge, or node (on demand). Deterministically surfaces split/50-50 probabilities, close runner-up gaps, high `none` mass, multi-source corroboration breakdown (`edge_evidence`), recorded contradictions with timestamps, superseded history, read/age usage stats, missing source provenance, and budget pruning. Pass `motivate: true` to additionally request an on-demand 2-4 sentence LLM explanation grounded strictly in the exact quotes and state Kev evaluated.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "decision_id": { "type": "string", "description": "Decision UUID from a prior epistia_check_claim, epistia_reason, or epistia_remember call" },
                    "edge_id": { "type": "string", "description": "Edge UUID to inspect for low margin, multi-source corroboration, conflicts, superseded history, or missing provenance" },
                    "node_id": { "type": "string", "description": "Node UUID to inspect for conflicting/unconfirmed edges, usage/age, and provenance gaps" },
                    "motivate": { "type": "boolean", "default": false, "description": "Optional: call the configured LLM to produce a concise 2-4 sentence natural-language explanation of the score grounded strictly in Kev's state & quotes (default false)" }
                }
            }
        },
        {
            "name": "epistia_resolve",
            "description": "Manage operational memory lifecycle without deleting history: resolve an open contradiction (pick a winner and mark the loser as `superseded` or `rejected`, or dismiss with `keep_both=true`), supersede an outdated edge with a newer edge (or inline `replacement` triple), explicitly confirm/reject a `proposed` edge with a recorded `reason`, or `update_node` to refresh a stale node's label/body/kind with atomic re-embedding.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["resolve_contradiction", "supersede", "confirm_edge", "reject_edge", "update_node", "update_edge", "alias_node", "unalias_node"],
                        "description": "Lifecycle action to perform"
                    },
                    "contradiction_id": { "type": "string", "description": "Required for action=resolve_contradiction" },
                    "winner_edge_id": { "type": "string", "description": "For resolve_contradiction: edge id to confirm (omit when keep_both=true)" },
                    "keep_both": { "type": "boolean", "default": false, "description": "For resolve_contradiction: mark conflict resolved while keeping both edges as-is" },
                    "loser_status": { "type": "string", "enum": ["superseded", "rejected"], "default": "superseded", "description": "For resolve_contradiction: status to apply to the losing edge (default: superseded)" },
                    "old_edge_id": { "type": "string", "description": "Required for action=supersede: outdated edge to mark superseded" },
                    "new_edge_id": { "type": "string", "description": "For action=supersede: existing newer edge id that replaces old_edge_id" },
                    "replacement": {
                        "type": "object",
                        "description": "For action=supersede (alternative to new_edge_id): create and confirm the replacement relation inline",
                        "properties": {
                            "src": { "type": "string" },
                            "rel_label": { "type": "string" },
                            "rel_body": { "type": "string", "description": "Optional general meaning of the relation type" },
                            "note": { "type": "string", "description": "Optional edge-specific detail stored on edge.evidence.note" },
                            "valid_from": { "type": "string", "description": "Optional ISO-8601 validity start for the replacement edge (also closes old edge's valid_until)" },
                            "valid_until": { "type": "string", "description": "Optional ISO-8601 validity exclusive end for the replacement edge" },
                            "dst": { "type": "string" }
                        },
                        "required": ["src", "rel_label", "dst"]
                    },
                    "edge_id": { "type": "string", "description": "Required for action=confirm_edge or reject_edge" },
                    "node_id": { "type": "string", "description": "For action=update_node: target node UUID (alternative to node_label)" },
                    "alias_id": { "type": "string", "description": "Required for action=alias_node or unalias_node: content node UUID to alias or unalias" },
                    "canonical_id": { "type": "string", "description": "Required for action=alias_node: canonical target content node UUID" },
                    "node_label": { "type": "string", "description": "For action=update_node: target content node label to resolve in the active namespace (alternative to node_id)" },
                    "label": { "type": "string", "description": "For action=update_node: new node label" },
                    "body": { "type": "string", "description": "For action=update_node: new node body (atomically re-embedded when changed)" },
                    "kind": { "type": "string", "description": "For action=update_node: new node kind (entity|concept|fact|event|document|claim)" },
                    "props": { "type": "object", "description": "For action=update_node: replace node.props JSON object (0 embedder calls when label/body unchanged)" },
                    "merge_props": { "type": "object", "description": "For action=update_node: RFC 7396 merge patch applied to node.props (null removes keys; 0 embedder calls when label/body unchanged)" },
                    "clear_props": { "type": "boolean", "default": false, "description": "For action=update_node: clear node.props to NULL (cannot be combined with props or merge_props)" },
                    "reason": { "type": "string", "description": "Human/session rationale recorded for future audit and explanation" },
                    "source_uri": { "type": "string", "default": "mcp://session/resolve", "description": "Optional provenance URI when creating an inline replacement or updating a node" },
                    "source_text": { "type": "string", "description": "Optional supporting quote stored when creating an inline replacement or updating a node" }
                },
                "required": ["action"]
            }
        },
        {
            "name": "epistia_workspace",
            "description": "Inspect or switch the active Epistia project database and/or namespace at runtime. Use action='status' to list all databases in --db-dir and configured aliases plus namespaces in the active DB; use action='switch' to change db/namespace (pass create=true to initialize a new project database in --db-dir inheriting default.yaml and cached judge caps).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["status", "switch", "resolve"],
                        "default": "status",
                        "description": "Inspect current workspace ('status'), switch active db/namespace ('switch'), or map a repo working directory to its matching DB ('resolve')"
                    },
                    "cwd": { "type": "string", "description": "For action='resolve': working directory path to match against existing project databases" },
                    "db": { "type": "string", "description": "Database name (alias or <name>.db inside --db-dir) to switch to" },
                    "namespace": { "type": "string", "description": "Namespace inside the target database" },
                    "profile": { "type": "string", "description": "Optional hybrid provider profile name from <db>.yaml (e.g. 'local' or 'cloud') to activate" },
                    "create": { "type": "boolean", "default": false, "description": "When true and db does not exist inside --db-dir, create it (copying default.yaml sidecar if present)" }
                }
            }
        },
        {
            "name": "epistia_open_view",
            "description": "Start, switch, inspect, or stop the embedded in-process Epistia View web inspector on localhost (127.0.0.1). Optionally pass db/namespace to switch first; returns a direct http://127.0.0.1:<port>/?ns=<ns> URL.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["open", "status", "stop"],
                        "default": "open",
                        "description": "Start/repoint the viewer ('open'), check status ('status'), or shut it down ('stop')"
                    },
                    "db": { "type": "string", "description": "Optional database name to switch to before opening the viewer" },
                    "namespace": { "type": "string", "description": "Optional namespace to switch to before opening the viewer" },
                    "port": { "type": "integer", "minimum": 1024, "maximum": 65535, "description": "Optional localhost port (default: first available port in 8090-8099)" },
                    "allow_debug": { "type": "boolean", "default": true, "description": "Enable Review/Entail debug actions on localhost (default: true)" }
                }
            }
        },
        {
            "name": "epistia_ask",
            "description": "Neuro-symbolic question router & executor (epistia-ask) for structured evidence packs (`evidence_pack`: fast 0-LLM/0-Judge or judge-verified with verbatim source spans), plural multi-answer queries (`list_matching`), single-winner lookups (`choice_question`), corpus-wide thematic overviews (`global_summary`), cross-layer contradiction audits (`cross_layer_contradictions`), bounded-parallel claim batches (`batch_atomic_claims`), negations (`negated_claim`), universal quantifiers (`universal_check`), counterexample searches (`counterexample_search`), and deterministic SQL/graph checks (`shared_targets`, `relation_counts`, `missing_relation`, `query_nodes`, `traverse`, `check_invariants`) with honest Open-World semantics. Pass either a structured `plan` (ZERO extra LLM hop — preferred for smart harnesses!) OR a free-text `question` routed via the configured local/cloud LLM (<db>.yaml `llm:` / EPISTIA_LLM_*). Set `include_source_spans: true` on any query to attach verbatim `edge_evidence` quotes and `mention`+`source` character slices.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "question": { "type": "string", "description": "Free-text question routed via the configured LLM into a typed QueryPlan (omit when passing `plan` directly)" },
                    "plan": {
                        "type": "object",
                        "description": "Explicit QueryPlan executed directly on core with zero router LLM call. Variants: `evidence_pack` ({query, mode?: 'fast'|'verified', node_kind?, props?, top_k?, hops?, max_edges?, include_source_spans?: true, max_spans_per_item?}), `atomic_claim` ({claim}), `batch_atomic_claims` ({claims: ['...' | {id, claim}], concurrency?}), `negated_claim` ({positive_claim}), `universal_check` ({node_kind?, subject_query?, predicate_template, props?}), `counterexample_search` ({search_query, predicate_template}), `cross_layer_contradictions` ({source_layers, reference_layers, rel_labels?, focus_query?, min_similarity?, max_pairs?, include_proposed_source?, record?}), `symbolic_check` ({check: {op: 'shared_targets'|'relation_counts'|'missing_relation'|'query_nodes'|'traverse'|'check_invariants', ...}; `traverse` supports mode 'neighborhood'|'reachable'|'path_between' with start_ids/start_slugs, target_ids/target_slugs, direction, rel_labels, layers, stop_layers, max_hops, max_nodes, max_edges, include_tentative; `check_invariants` evaluates batch declarative InvariantRule[] over kinds/layers/props/require_relation/require_props in 0 LLM / 0 Judge calls}), `choice_question` ({query, node_kind?, funnel?, hops?}), `list_matching` ({search_query, predicate_template with '{subject}', node_kind?, props?, max_candidates?, max_hops?}), or `global_summary` ({query, summary_layer?, limit?})."
                    },
                    "margin": { "type": "number", "minimum": 0.0, "maximum": 0.5, "description": "Optional decision margin override (default: DB default_margin)" },
                    "tag_threshold": { "type": "number", "minimum": 0.5, "maximum": 0.99, "description": "Optional judge probability threshold for relation tag resolution/induction (default: 0.85 or DB judge.tag_threshold)" },
                    "as_of": { "type": "string", "description": "Optional ISO-8601 point-in-time timestamp (e.g. '2025-03-01') for bi-temporal queries" },
                    "known_at": { "type": "string", "description": "Optional ISO-8601 transaction/system timestamp (Schema v10) reconstructing what the system knew at `known_at`" },
                    "layers": { "type": "array", "items": { "type": "string" }, "description": "Optional overlay layer filter (e.g. ['base', 'concepts']); omit to query across all layers" },
                    "include_source_spans": { "type": "boolean", "default": false, "description": "Attach verbatim `source_spans` hydrated from `edge_evidence` and `mention`+`source` tables (0 LLM, 0 Judge)" },
                    "max_spans_per_item": { "type": "integer", "minimum": 1, "maximum": 20, "description": "Maximum source citations attached per referenced node/edge (default: 3)" },
                    "include_node_props": { "type": "boolean", "default": false, "description": "Attach compact node `props` / materialization summary on returned EvidencePack seeds (default: false)" },
                    "surface_unmaterialized": { "type": "boolean", "default": false, "description": "Surface recalled `deferred`/`pending` base-layer hits as `data.unmaterialized_candidates` on EvidencePack results (default: false)" },
                    "auto_materialize": { "type": "boolean", "default": false, "description": "Opt-in: when deferred/pending base-layer sources match the query, automatically materialize up to `max_auto_materialize` of them via `epistia-ingest::materialize_nodes` and re-run the query once (default: false — keeps Ask strictly read-only unless requested)" },
                    "materialize_layer": { "type": "string", "default": "knowledge", "description": "Target overlay layer used when `auto_materialize: true` (default: 'knowledge')" },
                    "max_auto_materialize": { "type": "integer", "minimum": 1, "maximum": 10, "default": 3, "description": "Safety cap on how many deferred base nodes a single `auto_materialize: true` call may deepen (default: 3, max: 10)" },
                    "synthesize_answer": { "type": "boolean", "default": false, "description": "Decision-gated grounded answer synthesis: generates a concise evidence-grounded answer ONLY when Epistia's confidence gate passes (0 generator-LLM calls on `none_relevant`/`no_evidence`/`open_world_unproven`/`uncertain` abstention)" },
                    "allow_tentative_synthesis": { "type": "boolean", "default": false, "description": "Opt-in alongside `synthesize_answer: true`: allow tentative/below-margin evidence packs to synthesize an answer with an explicit uncertainty caveat (default: false)" },
                    "narrate": { "type": "boolean", "default": false, "description": "Optional separate prose narration via the configured LLM (default: false; callers normally render structured AskResult themselves)" }
                }
            }
        },
        {
            "name": "epistia_layers",
            "description": "Manage domain-agnostic overlay layers and Hierarchical Community Summaries within the active namespace: list layers with live node/edge counts (`list`), register or update layer metadata (`upsert`), remove an overlay layer (`delete`, refuses `'base'`), idempotently import/synchronize an external SQLite Epistia database into a target layer (`import`, preserving UUIDs so cross-layer edges remain intact), or build/incrementally refresh the 2-level Louvain + Kev-verified `summaries` overlay layer (`build_summaries`) that powers `epistia_ask(plan={kind:'global_summary', ...})`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "upsert", "delete", "import", "build_summaries", "promote", "materialize"],
                        "default": "list"
                    },
                    "name": { "type": "string", "description": "Layer name (slug: lowercase letters, digits, '-' or '_') for upsert/delete/import, or optional target summary layer name for build_summaries (default: 'summaries')" },
                    "label": { "type": "string", "description": "Optional human display label for upsert" },
                    "color": { "type": "string", "description": "Optional hex color (e.g. '#f59e0b') for Studio visualization" },
                    "description": { "type": "string", "description": "Optional layer description" },
                    "readonly": { "type": "boolean", "description": "Mark layer read-only (default false for upsert, true for import/build_summaries)" },
                    "sort_order": { "type": "integer", "default": 0, "description": "Display order in layer stack" },
                    "source_db": { "type": "string", "description": "For action='import': absolute path to external SQLite Epistia database" },
                    "source_namespace": { "type": "string", "default": "default", "description": "For action='import': namespace inside source_db to import" },
                    "source_layers": { "type": "array", "items": { "type": "string" }, "description": "For action='import' or 'build_summaries': optional subset of source layers (default: all for import, ['base'] for build_summaries)" },
                    "full_rebuild": { "type": "boolean", "default": false, "description": "For action='build_summaries': wipe and rebuild all summaries instead of incremental SHA-256 fingerprint reuse (default: false)" },
                    "max_community_size": { "type": "integer", "minimum": 5, "maximum": 200, "default": 35, "description": "For action='build_summaries': soft max Level-0 community size before recursive split (default: 35)" },
                    "verify_faithfulness": { "type": "boolean", "default": true, "description": "For action='build_summaries': run judge faithfulness gate on newly generated summaries (default: true)" },
                    "include_tentative": { "type": "boolean", "default": false, "description": "For action='build_summaries': include tentative judged edges during Louvain clustering (default: false)" },
                    "use_llm": { "type": "boolean", "description": "For action='build_summaries': synthesize prose via configured LLM (omit to auto-detect whether <db>.yaml `llm:` or EPISTIA_LLM_* is configured; pass false for fast deterministic extractive summaries)" },
                    "node_ids": { "type": "array", "items": { "type": "string" }, "description": "For action='promote' or 'materialize': target source node IDs" },
                    "tier": { "type": "string", "enum": ["eager", "deferred", "out_of_scope"], "default": "eager", "description": "For action='promote': target triage tier" },
                    "source": { "type": "string", "default": "manual", "description": "For action='promote': triage source label ('manual' or 'on_demand' protects nodes from automatic re-triage)" },
                    "reason": { "type": "string", "description": "For action='promote': optional human/agent reason recorded in node.props.triage_reason" },
                    "reference_date": { "type": "string", "description": "For action='materialize': optional ISO-8601 reference date anchor for temporal edges" },
                    "context_hint": { "type": "string", "description": "For action='materialize': optional domain/scope context hint prepended to extraction" },
                    "entail": { "type": "boolean", "default": true, "description": "For action='materialize': run surgical entailment and contradiction verification only on edges newly proposed by this run (default: true)" },
                    "refresh_summaries": { "type": "boolean", "default": false, "description": "For action='materialize': refresh 2-level community summaries after materializing (default: false)" }
                }
            }
        },
        {
            "name": "epistia_briefing",
            "description": "Zero-LLM (<50 ms) session context bootstrap for coding and research harnesses. Auto-matches the project database from `cwd` (or explicit `db`) and returns a token-budgeted briefing containing: relevant prior architectural decisions & traps for `task`, open contradictions, matching `deferred` base sources ready for on-demand materialization, the latest isolated session handoff from `epistia::app`, and Undo availability.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task": { "type": "string", "description": "Optional current task, bug, or feature description to retrieve targeted knowledge" },
                    "cwd": { "type": "string", "description": "Optional working directory / git repo path for automatic project database detection" },
                    "layers": { "type": "array", "items": { "type": "string" }, "description": "Optional overlay layer filter" },
                    "token_budget": { "type": "integer", "minimum": 250, "maximum": 8000, "default": 1500, "description": "Approximate token budget for returned knowledge snippets (default: 1500)" },
                    "include_homelab": { "type": "boolean", "default": false, "description": "Also pull top infrastructure hits from the 'homelab' DB if present (default: false)" }
                }
            }
        },
        {
            "name": "epistia_state",
            "description": "Manage isolated application & session state (`epistia::app`, Schema v9/v10) strictly outside the knowledge graph, FTS5, and vector embeddings: save/read session handoffs (`save_handoff`, `get_handoff`), store arbitrary scratchpad/plan documents (`put_doc`, `get_doc`, `list_docs`, `delete_doc`), inspect the audit log (`audit_log`), execute atomic graph Undo/Redo (`undo`, `redo`), inspect/restore soft-deleted nodes (`trash_list`, `trash_restore`), or inspect append-only bi-temporal revision history (`node_history`, `edge_history`).",
            "inputSchema": {
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["save_handoff", "get_handoff", "put_doc", "get_doc", "list_docs", "delete_doc", "audit_log", "undo", "redo", "trash_list", "trash_restore", "node_history", "edge_history"]
                    },
                    "kind": { "type": "string", "description": "Document kind for put_doc/get_doc/list_docs/delete_doc (e.g. 'plan', 'scratchpad')" },
                    "key": { "type": "string", "description": "Document or handoff key (default 'latest' for handoffs)" },
                    "title": { "type": "string", "description": "Optional display title" },
                    "summary": { "type": "string", "description": "Handoff summary text for save_handoff" },
                    "body": { "type": "string", "description": "Optional Markdown/text body for put_doc" },
                    "next_steps": { "type": "array", "items": { "type": "string" }, "description": "Pending next steps for save_handoff" },
                    "open_questions": { "type": "array", "items": { "type": "string" }, "description": "Open questions for save_handoff" },
                    "data": { "type": "object", "description": "Optional structured JSON payload for save_handoff or put_doc" },
                    "scope": { "type": "string", "description": "Optional scope filter for audit_log" },
                    "actor": { "type": "string", "description": "Actor name recorded for undo/redo (default: 'mcp-agent')" },
                    "node_id": { "type": "string", "description": "Node UUID for trash_restore or node_history" },
                    "edge_id": { "type": "string", "description": "Edge UUID for edge_history" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 200, "default": 20 }
                }
            }
        },
        {
            "name": "epistia_ingest",
            "description": "Directly ingest a local file (`path`) or inline UTF-8 text (`content`) into Epistia: auto-routes structured CSV/TSV/JSON/XML deterministically via `ingest_structured` (0 LLM calls, SHA-256 idempotent, bi-temporal `diff_upsert_source`, optional `--evaluate` Layer-2 overview) and Markdown/plain text via table-safe `update_document_with_progress`. Optionally runs 3-tier epistemic triage (`triage_scope`) and surgical edge verification (`entail: true`), streaming live MCP progress notifications.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Local file path (.md, .txt, .csv, .tsv, .json, .xml)" },
                    "content": { "type": "string", "description": "Inline UTF-8 content (alternative to `path`)" },
                    "filename": { "type": "string", "description": "Optional filename hint for format detection when using `content`" },
                    "source_uri": { "type": "string", "description": "Optional canonical provenance URI" },
                    "title": { "type": "string", "description": "Optional document/dataset title override" },
                    "layer": { "type": "string", "default": "base", "description": "Target layer (default: 'base')" },
                    "mode": { "type": "string", "enum": ["auto", "structured", "markdown"], "default": "auto" },
                    "update": { "type": "boolean", "default": true, "description": "Incremental v1->v2 diff update for Markdown (default: true)" },
                    "reference_date": { "type": "string", "description": "Optional ISO-8601 validity anchor (valid_from)" },
                    "evaluate": { "type": "string", "enum": ["none", "dataset", "auto"], "default": "none", "description": "Optional Layer-2 semantic evaluation for structured CSV/JSON/XML" },
                    "semantic_layer": { "type": "string", "default": "knowledge", "description": "Target overlay layer for structured evaluation" },
                    "group_by": { "type": "string", "description": "Optional explicit dimension column for CSV/tabular JSON grouping" },
                    "max_graph_records": { "type": "integer", "minimum": 1, "maximum": 5000, "default": 250 },
                    "triage_scope": { "type": "string", "description": "Optional scope_context to run 3-tier epistemic triage on ingested nodes" },
                    "triage_mode": { "type": "string", "enum": ["lazy", "conservative", "eager"], "default": "lazy" },
                    "entail": { "type": "boolean", "default": false, "description": "Run surgical entailment and contradiction verification on newly proposed edges (default: false)" }
                }
            }
        }
    ]);

    // Attach standard MCP Tool Annotations (`readOnlyHint`, `destructiveHint`, `idempotentHint`,
    // `openWorldHint`) and uniform per-call `db`, `namespace`, and `compact` parameters on every tool.
    if let Some(arr) = tools.as_array_mut() {
        for tool in arr.iter_mut() {
            let name = tool
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let annotations = match name.as_str() {
                "epistia_recall"
                | "epistia_briefing"
                | "epistia_check_claim"
                | "epistia_reason"
                | "epistia_explain_uncertainty"
                | "epistia_open_view" => json!({
                    "readOnlyHint": true,
                    "destructiveHint": false,
                    "idempotentHint": true,
                    "openWorldHint": false
                }),
                "epistia_ask" => json!({
                    "readOnlyHint": false,
                    "destructiveHint": false,
                    "idempotentHint": true,
                    "openWorldHint": false
                }),
                "epistia_workspace" => json!({
                    "readOnlyHint": false,
                    "destructiveHint": false,
                    "idempotentHint": true,
                    "openWorldHint": false
                }),
                "epistia_remember" | "epistia_ingest" | "epistia_state" => json!({
                    "readOnlyHint": false,
                    "destructiveHint": false,
                    "idempotentHint": false,
                    "openWorldHint": false
                }),
                "epistia_resolve" | "epistia_layers" => json!({
                    "readOnlyHint": false,
                    "destructiveHint": true,
                    "idempotentHint": false,
                    "openWorldHint": false
                }),
                _ => json!({
                    "readOnlyHint": false,
                    "destructiveHint": false,
                    "idempotentHint": false,
                    "openWorldHint": false
                }),
            };
            tool["annotations"] = annotations;

            if let Some(props) = tool
                .get_mut("inputSchema")
                .and_then(|s| s.get_mut("properties"))
                .and_then(Value::as_object_mut)
            {
                props.entry("db".to_string()).or_insert_with(|| {
                    json!({
                        "type": "string",
                        "description": "Optional per-call database override (stateless & multi-agent safe; never mutates the global active workspace)"
                    })
                });
                props.entry("namespace".to_string()).or_insert_with(|| {
                    json!({
                        "type": "string",
                        "description": "Optional per-call namespace override (stateless & multi-agent safe)"
                    })
                });
                props.entry("compact".to_string()).or_insert_with(|| {
                    json!({
                        "type": "boolean",
                        "default": false,
                        "description": "When true, strips null/empty fields and verbose telemetry to save 40-60% response tokens"
                    })
                });
            }
        }
    }
    tools
}

pub async fn call_tool(state: &McpState, name: &str, args: Value) -> Result<Value, String> {
    call_tool_with_progress(state, name, args, None).await
}

pub async fn call_tool_with_progress(
    state: &McpState,
    name: &str,
    args: Value,
    progress: Option<ProgressSink>,
) -> Result<Value, String> {
    let req_db = args.get("db").and_then(Value::as_str).map(str::to_string);
    let req_ns = args
        .get("namespace")
        .and_then(Value::as_str)
        .map(str::to_string);
    let compact = args
        .get("compact")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let res = match name {
        "epistia_workspace" => tool_workspace(state, args).await,
        "epistia_open_view" => tool_open_view(state, args).await,
        "epistia_ask" => {
            tool_ask(state, args, req_db.as_deref(), req_ns.as_deref(), progress).await
        }
        "epistia_remember" => {
            tool_remember(state, args, req_db.as_deref(), req_ns.as_deref()).await
        }
        "epistia_layers" => {
            tool_layers(state, args, req_db.as_deref(), req_ns.as_deref(), progress).await
        }
        "epistia_briefing" => tool_briefing(state, args).await,
        "epistia_state" => tool_state(state, args).await,
        "epistia_ingest" => tool_ingest(state, args, progress).await,
        "epistia_explain_uncertainty" => {
            tool_explain_uncertainty(state, args, req_db.as_deref(), req_ns.as_deref()).await
        }
        _ => {
            let (_, _, c) = state
                .resolve_context(req_db.as_deref(), req_ns.as_deref())
                .await?;
            match name {
                "epistia_recall" => tool_recall(&c, args).await,
                "epistia_check_claim" => tool_check_claim(&c, args).await,
                "epistia_reason" => tool_reason(&c, args).await,
                "epistia_resolve" => tool_resolve(&c, args).await,
                other => Err(format!("unknown tool: {other}")),
            }
        }
    }?;

    if compact {
        Ok(compact_tool_output(res))
    } else {
        Ok(res)
    }
}

// ── 9. epistia_ask (neuro-symbolic router & executor) ─────────────────────────

#[derive(Deserialize)]
struct AskToolArgs {
    question: Option<String>,
    plan: Option<epistia_ask::QueryPlan>,
    margin: Option<f32>,
    tag_threshold: Option<f32>,
    as_of: Option<String>,
    known_at: Option<String>,
    layers: Option<Vec<String>>,
    #[serde(default)]
    include_source_spans: bool,
    max_spans_per_item: Option<usize>,
    #[serde(default)]
    include_node_props: bool,
    #[serde(default)]
    surface_unmaterialized: bool,
    #[serde(default)]
    auto_materialize: bool,
    materialize_layer: Option<String>,
    max_auto_materialize: Option<usize>,
    #[serde(default)]
    synthesize_answer: bool,
    #[serde(default)]
    allow_tentative_synthesis: bool,
    #[serde(default)]
    narrate: bool,
}

fn plan_query_hint(plan: &epistia_ask::QueryPlan, question: Option<&str>) -> Option<String> {
    if let Some(q) = question.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(q.to_string());
    }
    match plan {
        epistia_ask::QueryPlan::EvidencePack { query, .. }
        | epistia_ask::QueryPlan::ChoiceQuestion { query, .. }
        | epistia_ask::QueryPlan::GlobalSummary { query, .. } => Some(query.clone()),
        epistia_ask::QueryPlan::AtomicClaim { claim, .. } => Some(claim.clone()),
        epistia_ask::QueryPlan::NegatedClaim { positive_claim, .. } => Some(positive_claim.clone()),
        epistia_ask::QueryPlan::ListMatching { search_query, .. }
        | epistia_ask::QueryPlan::CounterexampleSearch { search_query, .. } => {
            Some(search_query.clone())
        }
        epistia_ask::QueryPlan::UniversalCheck { subject_query, .. } => subject_query.clone(),
        _ => None,
    }
}

async fn discover_unmaterialized_ids(
    epistia: &Epistia,
    res: &epistia_ask::AskResult,
    question: Option<&str>,
    as_of: Option<&str>,
    layers: Option<&[String]>,
    cap: usize,
) -> Vec<String> {
    if let Some(arr) = res
        .data
        .get("unmaterialized_candidates")
        .and_then(Value::as_array)
    {
        return arr
            .iter()
            .filter_map(|c| c.get("node_id").and_then(Value::as_str).map(str::to_string))
            .take(cap)
            .collect();
    }
    let Some(q) = plan_query_hint(&res.plan, question) else {
        return Vec::new();
    };
    let probe_plan = epistia_ask::QueryPlan::EvidencePack {
        query: q,
        mode: "fast".into(),
        node_kind: None,
        props: Vec::new(),
        top_k: Some(cap.max(5)),
        hops: Some(0),
        max_edges: Some(10),
        include_source_spans: false,
        max_spans_per_item: None,
        as_of: as_of.map(str::to_string),
        layers: layers.map(|l| l.to_vec()),
    };
    let Ok(probe) = epistia_ask::execute_plan_with_opts(
        epistia,
        &probe_plan,
        &epistia_ask::ExecuteOpts {
            surface_unmaterialized: true,
            ..Default::default()
        },
    )
    .await
    else {
        return Vec::new();
    };
    probe
        .data
        .get("unmaterialized_candidates")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|c| c.get("node_id").and_then(Value::as_str).map(str::to_string))
                .take(cap)
                .collect()
        })
        .unwrap_or_default()
}

async fn tool_ask(
    state: &McpState,
    args: Value,
    req_db: Option<&str>,
    req_ns: Option<&str>,
    progress: Option<ProgressSink>,
) -> Result<Value, String> {
    let p: AskToolArgs = serde_json::from_value(args).map_err(|e| format!("invalid args: {e}"))?;
    let (_, db_path, epistia) = state.resolve_context(req_db, req_ns).await?;
    let surface = p.surface_unmaterialized || p.auto_materialize;
    let exec_opts = epistia_ask::ExecuteOpts {
        margin: p.margin,
        known_at: p.known_at.clone(),
        include_source_spans: p.include_source_spans,
        max_spans_per_item: p.max_spans_per_item,
        include_node_props: p.include_node_props,
        surface_unmaterialized: surface,
    };

    let mut res = if let Some(mut plan) = p.plan {
        epistia_ask::apply_plan_overrides(&mut plan, p.tag_threshold, p.as_of.clone());
        plan.set_layers_if_unset(p.layers.clone());
        epistia_ask::execute_plan_with_opts(&epistia, &plan, &exec_opts).await?
    } else if let Some(question) = p.question.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let (llm_cfg, fb_cfg, cooldown) = epistia_ask::LlmConfig::load_with_fallback(
            db_path.as_deref(),
            epistia.active_profile(),
        );
        let llm = epistia_ask::build_llm(llm_cfg, fb_cfg, cooldown)?;
        let asker = epistia_ask::Asker::new(epistia.clone(), std::sync::Arc::from(llm));
        asker
            .ask(
                question,
                epistia_ask::AskOpts {
                    margin: p.margin,
                    tag_threshold: p.tag_threshold,
                    as_of: p.as_of.clone(),
                    known_at: p.known_at.clone(),
                    layers: p.layers.clone(),
                    narrate: false, // narrate after optional auto_materialize pass
                    include_source_spans: p.include_source_spans,
                    max_spans_per_item: p.max_spans_per_item,
                    include_node_props: p.include_node_props,
                    surface_unmaterialized: surface,
                    ..Default::default()
                },
            )
            .await?
    } else {
        return Err("epistia_ask requires either `plan` (zero-LLM direct execution) or `question` (routed via configured LLM)".into());
    };

    // Opt-in auto-materialization pass (capped by max_auto_materialize, default 3):
    // materializes deferred base hits and re-executes the finalized QueryPlan once.
    let mut auto_mat_meta: Option<Value> = None;
    if p.auto_materialize {
        let cap = p.max_auto_materialize.unwrap_or(3).clamp(1, 10);
        let cand_ids = discover_unmaterialized_ids(
            &epistia,
            &res,
            p.question.as_deref(),
            p.as_of.as_deref(),
            p.layers.as_deref(),
            cap,
        )
        .await;
        if !cand_ids.is_empty() {
            let target_layer = p
                .materialize_layer
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("knowledge")
                .to_string();
            let path_ref = db_path
                .as_deref()
                .unwrap_or_else(|| std::path::Path::new("epistia.db"));
            let (cfg, fb, cooldown) =
                epistia_ingest::LlmConfig::load_with_fallback(path_ref, epistia.active_profile());
            let ingest_llm = epistia_ingest::build_llm(cfg, fb, cooldown)?;
            let mat_opts = epistia_ingest::MaterializeOpts {
                target_layer: target_layer.clone(),
                reference_date: p.as_of.clone(),
                ..Default::default()
            };
            let prog_cb = progress.clone();
            let mat_rep = epistia_ingest::materialize_nodes_with_progress(
                &epistia,
                ingest_llm.as_ref(),
                &cand_ids,
                &mat_opts,
                move |mp| {
                    report_progress(
                        prog_cb.as_ref(),
                        mp.index as f64,
                        Some(mp.total.max(1) as f64),
                        format!(
                            "Auto-materialized {}/{}: {} ({})",
                            mp.index, mp.total, mp.label, mp.status
                        ),
                    );
                },
            )
            .await?;
            if mat_rep.nodes_materialized > 0 {
                let mut refreshed_plan = res.plan.clone();
                if let Some(mut ls) = refreshed_plan.layers() {
                    if !ls.iter().any(|l| l == &target_layer) {
                        ls.push(target_layer.clone());
                        // Re-scope only if caller passed explicit layers excluding target_layer
                        refreshed_plan.set_layers_if_unset(Some(ls));
                    }
                }
                res = epistia_ask::execute_plan_with_opts(&epistia, &refreshed_plan, &exec_opts)
                    .await?;
            }
            auto_mat_meta = Some(json!({
                "node_ids": cand_ids,
                "target_layer": target_layer,
                "report": mat_rep,
            }));
        }
    }

    if p.synthesize_answer {
        let syn_opts = epistia_ask::SynthesisOpts {
            allow_tentative: p.allow_tentative_synthesis,
        };
        let (allowed, _, gate_reason) = epistia_ask::evaluate_synthesis_gate(&res, syn_opts);
        if !allowed {
            // Hard epistemic gate: 0 LLM calls, do not even require an LLM config on abstention!
            res.data["synthesis_gated"] = json!(true);
            res.data["synthesis_tentative"] = json!(false);
            res.data["synthesis_gate_reason"] = json!(gate_reason);
            res.data["synthesized_answer"] = Value::Null;
        } else {
            let (llm_cfg, fb_cfg, cooldown) = epistia_ask::LlmConfig::load_with_fallback(
                db_path.as_deref(),
                epistia.active_profile(),
            );
            let llm = epistia_ask::build_llm(llm_cfg, fb_cfg, cooldown)?;
            let q_hint = plan_query_hint(&res.plan, p.question.as_deref())
                .unwrap_or_else(|| "Answer based strictly on the retrieved evidence".into());
            let syn = epistia_ask::synthesize_grounded_answer(
                llm.as_ref(),
                &q_hint,
                &res,
                syn_opts,
            )
            .await?;
            res.data["synthesis_gated"] = json!(syn.gated_out);
            res.data["synthesis_tentative"] = json!(syn.tentative);
            res.data["synthesis_gate_reason"] = json!(syn.gate_reason);
            if let Some(ans) = syn.answer {
                res.data["synthesized_answer"] = json!(ans);
                if res.narration.is_none() {
                    res.narration = Some(ans);
                }
            } else {
                res.data["synthesized_answer"] = Value::Null;
            }
        }
    } else if p.narrate {
        let (llm_cfg, fb_cfg, cooldown) = epistia_ask::LlmConfig::load_with_fallback(
            db_path.as_deref(),
            epistia.active_profile(),
        );
        let llm = epistia_ask::build_llm(llm_cfg, fb_cfg, cooldown)?;
        let q = p
            .question
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("Summarize this QueryPlan verdict");
        res.narration = Some(epistia_ask::narrate(llm.as_ref(), q, &res).await?);
    }

    eprintln!(
        "epistia-mcp ask ns={} status={:?} duration_ms={} judge_calls={}",
        res.namespace,
        res.status,
        res.telemetry["duration_ms"].as_u64().unwrap_or(0),
        res.telemetry["judge_calls"].as_u64().unwrap_or(0),
    );
    let mut out_val = serde_json::to_value(res).map_err(|e| e.to_string())?;
    if let Some(am) = auto_mat_meta {
        out_val["auto_materialized"] = am;
    }
    Ok(out_val)
}

// ── 7. epistia_workspace & 8. epistia_open_view ────────────────────────────────

#[derive(Deserialize)]
struct WorkspaceArgs {
    #[serde(default = "default_status_action")]
    action: String,
    db: Option<String>,
    namespace: Option<String>,
    profile: Option<String>,
    cwd: Option<String>,
    #[serde(default)]
    create: bool,
}
fn default_status_action() -> String { "status".to_string() }

async fn tool_workspace(state: &McpState, args: Value) -> Result<Value, String> {
    let p: WorkspaceArgs = serde_json::from_value(args).map_err(|e| format!("invalid args: {e}"))?;
    match p.action.as_str() {
        "status" => Ok(state.status().await),
        "resolve" => {
            let cwd = p
                .cwd
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("epistia_workspace action='resolve' requires `cwd`")?;
            Ok(state.resolve_for_cwd(cwd).await)
        }
        "switch" => {
            if p.db.is_none() && p.namespace.is_none() && p.profile.is_none() {
                return Err("epistia_workspace action='switch' requires at least `db`, `namespace`, or `profile`".into());
            }
            state
                .switch_with_profile(
                    p.db.as_deref(),
                    p.namespace.as_deref(),
                    p.profile.as_deref(),
                    p.create,
                )
                .await
        }
        other => Err(format!("unknown workspace action '{other}'; expected 'status', 'switch', or 'resolve'")),
    }
}

#[derive(Deserialize)]
struct OpenViewArgs {
    #[serde(default = "default_open_action")]
    action: String,
    db: Option<String>,
    namespace: Option<String>,
    port: Option<u16>,
    #[serde(default = "default_true")]
    allow_debug: bool,
}
fn default_open_action() -> String { "open".to_string() }

async fn tool_open_view(state: &McpState, args: Value) -> Result<Value, String> {
    let p: OpenViewArgs = serde_json::from_value(args).map_err(|e| format!("invalid args: {e}"))?;
    match p.action.as_str() {
        "status" => Ok(state.view_status().await),
        "stop" => Ok(state.stop_view().await),
        "open" => {
            if p.db.is_some() || p.namespace.is_some() {
                state
                    .switch(p.db.as_deref(), p.namespace.as_deref(), false)
                    .await?;
            }
            state.open_view(p.port, p.allow_debug).await
        }
        other => Err(format!("unknown view action '{other}'; expected 'open', 'status', or 'stop'")),
    }
}

// ── 10. epistia_layers ────────────────────────────────────────────────────────

#[derive(Deserialize)]
struct LayersArgs {
    #[serde(default = "default_list_action")]
    action: String,
    name: Option<String>,
    label: Option<String>,
    color: Option<String>,
    description: Option<String>,
    readonly: Option<bool>,
    #[serde(default)]
    sort_order: i64,
    source_db: Option<String>,
    source_namespace: Option<String>,
    source_layers: Option<Vec<String>>,
    #[serde(default)]
    full_rebuild: bool,
    max_community_size: Option<usize>,
    #[serde(default = "default_true")]
    verify_faithfulness: bool,
    #[serde(default)]
    include_tentative: bool,
    use_llm: Option<bool>,
    #[serde(default)]
    node_ids: Vec<String>,
    tier: Option<String>,
    source: Option<String>,
    reason: Option<String>,
    reference_date: Option<String>,
    context_hint: Option<String>,
    entail: Option<bool>,
    #[serde(default)]
    refresh_summaries: bool,
}
fn default_list_action() -> String { "list".to_string() }

async fn tool_layers(
    state: &McpState,
    args: Value,
    req_db: Option<&str>,
    req_ns: Option<&str>,
    progress: Option<ProgressSink>,
) -> Result<Value, String> {
    let p: LayersArgs = serde_json::from_value(args).map_err(|e| format!("invalid args: {e}"))?;
    let (_, db_path, c) = state.resolve_context(req_db, req_ns).await?;
    let ns = c.namespace();
    match p.action.as_str() {
        "list" => {
            let layers = c.list_layers().await.map_err(|e| e.to_string())?;
            Ok(json!({ "namespace": ns, "layers": layers }))
        }
        "upsert" => {
            let name = p
                .name
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("epistia_layers action='upsert' requires `name`")?;
            let meta = LayerMeta {
                name: name.to_string(),
                label: p.label,
                color: p.color,
                description: p.description,
                readonly: p.readonly.unwrap_or(false),
                source_ref: None,
                sort_order: p.sort_order,
            };
            c.upsert_layer(meta).await.map_err(|e| e.to_string())?;
            let layers = c.list_layers().await.map_err(|e| e.to_string())?;
            Ok(json!({ "namespace": ns, "upserted": name, "layers": layers }))
        }
        "delete" => {
            let name = p
                .name
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("epistia_layers action='delete' requires `name`")?;
            let (nodes_deleted, edges_deleted) =
                c.delete_layer(name).await.map_err(|e| e.to_string())?;
            Ok(json!({
                "namespace": ns,
                "deleted": name,
                "nodes_deleted": nodes_deleted,
                "edges_deleted": edges_deleted,
            }))
        }
        "import" => {
            let target_layer = p
                .name
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("epistia_layers action='import' requires target layer `name`")?;
            let source_db = p
                .source_db
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("epistia_layers action='import' requires `source_db` path")?;
            let source_ns = p
                .source_namespace
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("default");
            let readonly = p.readonly.unwrap_or(true);
            let report = c
                .import_layer_from_sqlite(
                    source_db,
                    source_ns,
                    p.source_layers.as_deref(),
                    target_layer,
                    readonly,
                )
                .await
                .map_err(|e| e.to_string())?;
            serde_json::to_value(report).map_err(|e| e.to_string())
        }
        "build_summaries" => {
            let mut opts = epistia_ingest::SummaryBuildOpts::default();
            if let Some(name) = p.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                opts.target_layer = name.to_string();
            }
            if let Some(src) = p.source_layers {
                let cleaned: Vec<String> = src
                    .into_iter()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if !cleaned.is_empty() {
                    opts.source_layers = cleaned;
                }
            }
            if let Some(mx) = p.max_community_size {
                opts.max_community_size = mx.clamp(5, 200);
            }
            opts.incremental = !p.full_rebuild;
            opts.verify_faithfulness = p.verify_faithfulness;
            opts.include_tentative = p.include_tentative;
            if let Some(ro) = p.readonly {
                opts.mark_readonly = ro;
            }
            let path_ref = db_path
                .as_deref()
                .unwrap_or_else(|| std::path::Path::new("epistia.db"));
            let llm: Option<Box<dyn epistia_ingest::Llm>> = match p.use_llm {
                Some(false) => None,
                Some(true) => {
                    let (cfg, fb, cooldown) =
                        epistia_ingest::LlmConfig::load_with_fallback(path_ref, c.active_profile());
                    epistia_ingest::build_llm(cfg, fb, cooldown).ok()
                }
                None => match epistia_ingest::LlmConfig::try_load_configured(
                    Some(path_ref),
                    c.active_profile(),
                ) {
                    Some((cfg, fb, cooldown)) => epistia_ingest::build_llm(cfg, fb, cooldown).ok(),
                    None => None,
                },
            };
            let report = epistia_ingest::build_community_summaries(&c, llm.as_deref(), &opts).await?;
            serde_json::to_value(report).map_err(|e| e.to_string())
        }
        "promote" => {
            if p.node_ids.is_empty() {
                return Err("epistia_layers action='promote' requires non-empty `node_ids`".into());
            }
            let tier_raw = p.tier.as_deref().unwrap_or("eager");
            let tier = epistia_ingest::TriageTier::from_str_opt(tier_raw)
                .ok_or_else(|| format!("invalid tier '{tier_raw}'; expected 'eager', 'deferred', or 'out_of_scope'"))?;
            let src = p.source.as_deref().unwrap_or("manual");
            let updated = epistia_ingest::promote_nodes(&c, &p.node_ids, tier, src, p.reason.as_deref()).await?;
            Ok(json!({
                "namespace": ns,
                "updated": updated,
                "tier": tier.as_str(),
                "source": src,
            }))
        }
        "materialize" => {
            if p.node_ids.is_empty() {
                return Err("epistia_layers action='materialize' requires non-empty `node_ids`".into());
            }
            let target_layer = p
                .name
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("knowledge")
                .to_string();
            let path_ref = db_path
                .as_deref()
                .unwrap_or_else(|| std::path::Path::new("epistia.db"));
            let (cfg, fb, cooldown) =
                epistia_ingest::LlmConfig::load_with_fallback(path_ref, c.active_profile());
            let llm = epistia_ingest::build_llm(cfg, fb, cooldown)?;
            let opts = epistia_ingest::MaterializeOpts {
                target_layer: target_layer.clone(),
                reference_date: p.reference_date,
                context_hint: p.context_hint,
                entail: p.entail.unwrap_or(true),
                refresh_summaries: p.refresh_summaries,
                ..Default::default()
            };
            let prog_cb = progress.clone();
            let report = epistia_ingest::materialize_nodes_with_progress(
                &c,
                llm.as_ref(),
                &p.node_ids,
                &opts,
                move |mp| {
                    report_progress(
                        prog_cb.as_ref(),
                        mp.index as f64,
                        Some(mp.total.max(1) as f64),
                        format!(
                            "Materialized {}/{}: {} ({})",
                            mp.index, mp.total, mp.label, mp.status
                        ),
                    );
                },
            )
            .await?;
            Ok(json!({
                "namespace": ns,
                "target_layer": target_layer,
                "report": report,
            }))
        }
        other => Err(format!(
            "unknown layers action '{other}'; expected 'list', 'upsert', 'delete', 'import', 'build_summaries', 'promote', or 'materialize'"
        )),
    }
}

// ── 1. epistia_recall ─────────────────────────────────────────────────────────

#[derive(Deserialize)]
struct RecallArgs {
    query: String,
    mode: Option<String>,
    kind: Option<String>,
    #[serde(default = "default_recall_limit")]
    limit: usize,
    #[serde(default = "default_recall_hops")]
    hops: u8,
    #[serde(default = "default_true")]
    include_proposed: bool,
    #[serde(default)]
    include_superseded: bool,
    as_of: Option<String>,
    known_at: Option<String>,
    layers: Option<Vec<String>>,
}
fn default_recall_limit() -> usize { 10 }
fn default_recall_hops() -> u8 { 1 }
fn default_true() -> bool { true }

async fn tool_recall(c: &Epistia, args: Value) -> Result<Value, String> {
    let p: RecallArgs = serde_json::from_value(args).map_err(|e| format!("invalid args: {e}"))?;
    let limit = p.limit.clamp(1, 50);
    let hops = p.hops.min(3);
    let mode = p
        .mode
        .as_deref()
        .unwrap_or(if c.embedder().is_some() { "hybrid" } else { "text" });
    let ns = c.namespace();

    if mode == "ppr" {
        let mut seed_ids: Vec<String> = Vec::new();
        let mut seed_seen: HashSet<String> = HashSet::new();
        if let Ok(exact) = c.find_exact_label_matches(&p.query, 6).await {
            for (id, _) in exact {
                if seed_seen.insert(id.clone()) {
                    seed_ids.push(id);
                }
            }
        }
        let seed_hits = if c.embedder().is_some() {
            match c.recall(&p.query, RecallOpts::hybrid(6).layers_opt(p.layers.clone())).await {
                Ok(h) => h,
                Err(_) => c
                    .recall(&p.query, RecallOpts::text_only(6).layers_opt(p.layers.clone()))
                    .await
                    .unwrap_or_default(),
            }
        } else {
            c.recall(&p.query, RecallOpts::text_only(6).layers_opt(p.layers.clone()))
                .await
                .unwrap_or_default()
        };
        for h in seed_hits {
            if seed_ids.len() >= 10 {
                break;
            }
            if seed_seen.insert(h.id.clone()) {
                seed_ids.push(h.id);
            }
        }
        if seed_ids.is_empty() {
            return Ok(json!({
                "namespace": ns,
                "mode": "ppr",
                "ppr_seeds": [],
                "hits": [],
                "context_edges": [],
                "contradictions": [],
                "note": "No seed nodes matched query for Personalized PageRank."
            }));
        }

        let kind_filter = p.kind.as_deref().map(str::trim).filter(|s| !s.is_empty());
        let ppr_top = if kind_filter.is_some() {
            (limit * 3).min(80)
        } else {
            limit
        };
        let ppr_res = c
            .ppr(
                PprOpts::from(&seed_ids)
                    .damping(0.50)
                    .top_k(ppr_top)
                    .use_specificity(true)
                    .bidirectional(true)
                    .include_proposed(p.include_proposed)
                    .as_of_opt(p.as_of.clone())
                    .known_at_opt(p.known_at.clone())
                    .layers_opt(p.layers.clone()),
            )
            .await
            .map_err(|e| e.to_string())?;

        let mut ppr_hits = ppr_res.hits;
        if let Some(k) = kind_filter {
            ppr_hits.retain(|h| epistia::kind_matches_filter(&h.kind, k));
            ppr_hits.truncate(limit);
        }

        let mut all_ids: Vec<String> = ppr_hits.iter().map(|h| h.id.clone()).collect();
        for sid in &seed_ids {
            if !all_ids.contains(sid) {
                all_ids.push(sid.clone());
            }
        }
        let nodes_map: HashMap<String, Node> = c
            .store()
            .nodes_by_ids(ns, &all_ids)
            .await
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(|n| (n.id.clone().unwrap_or_default(), n))
            .collect();
        let hit_ids: Vec<String> = ppr_hits.iter().map(|h| h.id.clone()).collect();
        let mentions_map = mentions_for_nodes(c, &hit_ids).await;
        let node_usage_map = c.store().node_usage_stats(ns, &hit_ids).await;

        let hits_json: Vec<Value> = ppr_hits
            .iter()
            .enumerate()
            .map(|(idx, h)| {
                let node = nodes_map.get(&h.id);
                let body = node.map(|n| n.body.as_str()).unwrap_or("");
                let layer = node.map(|n| n.layer.as_str()).unwrap_or(DEFAULT_LAYER);
                let usage = node_usage_map.get(&h.id);
                json!({
                    "id": h.id,
                    "label": h.label,
                    "kind": h.kind,
                    "layer": layer,
                    "body": body,
                    "props": node.and_then(|n| n.props.clone()),
                    "rank": idx + 1,
                    "ppr_score": (h.score * 10_000.0).round() / 10_000.0,
                    "specificity": (h.specificity * 10_000.0).round() / 10_000.0,
                    "is_seed": h.is_seed,
                    "created_at": usage.map(|u| u.created_at.as_str()),
                    "age_days": usage.map(|u| round2(u.age_days)),
                    "usage": usage.map(|u| json!({
                        "use_count": u.use_count,
                        "recall_hits": u.recall_hits,
                        "traversal_visits": u.traversal_visits,
                        "judge_inclusions": u.judge_inclusions,
                        "last_used_at": u.last_used_at,
                    })),
                    "mentions": mentions_map.get(&h.id).cloned().unwrap_or_default(),
                })
            })
            .collect();

        let seed_labels: Vec<Value> = seed_ids
            .iter()
            .map(|id| {
                let lbl = nodes_map.get(id).map(|n| n.label.as_str()).unwrap_or(id.as_str());
                json!({ "id": id, "label": lbl })
            })
            .collect();

        let ctx_seeds: Vec<String> = hit_ids.iter().take(5).cloned().collect();
        let (context_edges, contradictions) = if hops > 0 && !ctx_seeds.is_empty() {
            bidirectional_context(
                c,
                ns,
                &ctx_seeds,
                hops,
                p.include_proposed,
                p.include_superseded,
                p.as_of.as_deref(),
                p.layers.as_deref(),
                true,
            )
            .await
        } else {
            (Vec::new(), Vec::new())
        };

        return Ok(json!({
            "namespace": ns,
            "mode": "ppr",
            "ppr_seeds": seed_labels,
            "hits": hits_json,
            "context_edges": context_edges,
            "contradictions": contradictions,
            "note": "ppr_score is a Personalized PageRank random-walk score weighted by local Node Specificity (not a judge-calibrated probability, D38). Use epistia_check_claim or epistia_reason for judge-calibrated certainty."
        }));
    }

    let kind_filter = p.kind.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let is_metanode_kind = kind_filter.is_some_and(|k| {
        k.eq_ignore_ascii_case("relation") || k.eq_ignore_ascii_case("label")
    });
    let fetch = if kind_filter.is_some() && !is_metanode_kind {
        (limit * 3).max(40)
    } else {
        limit
    };
    let mut opts = match mode {
        "hybrid" => RecallOpts::hybrid(fetch),
        "semantic" => RecallOpts::semantic_only(fetch),
        _ => RecallOpts::text_only(fetch),
    }
    .layers_opt(p.layers.clone())
    .as_of_opt(p.as_of.clone())
    .known_at_opt(p.known_at.clone());
    if is_metanode_kind {
        if let Some(k) = kind_filter {
            opts = opts.kind(k);
        }
    }
    let mut hits = c.recall(&p.query, opts).await.map_err(|e| e.to_string())?;
    if !is_metanode_kind {
        if let Some(k) = kind_filter {
            hits.retain(|h| epistia::kind_matches_filter(&h.kind, k));
            hits.truncate(limit);
        }
    }
    let hit_ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
    let nodes_map: HashMap<String, Node> = if p.known_at.is_some() || p.as_of.is_some() {
        let mut map = HashMap::new();
        for id in &hit_ids {
            if let Ok(Some(n)) = c
                .get_node_at(id, p.as_of.as_deref(), p.known_at.as_deref())
                .await
            {
                map.insert(id.clone(), n);
            }
        }
        map
    } else {
        c.store()
            .nodes_by_ids(ns, &hit_ids)
            .await
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(|n| (n.id.clone().unwrap_or_default(), n))
            .collect()
    };

    let mentions_map = mentions_for_nodes(c, &hit_ids).await;
    let node_usage_map = c.store().node_usage_stats(ns, &hit_ids).await;
    let hits_json: Vec<Value> = hits
        .iter()
        .map(|h| {
            let node = nodes_map.get(&h.id);
            let body = node.map(|n| n.body.as_str()).unwrap_or("");
            let layer = node.map(|n| n.layer.as_str()).unwrap_or(DEFAULT_LAYER);
            let usage = node_usage_map.get(&h.id);
            json!({
                "id": h.id,
                "label": h.label,
                "kind": h.kind,
                "layer": layer,
                "body": body,
                "props": node.and_then(|n| n.props.clone()),
                "rank": h.rank,
                "rrf": h.rrf,
                "via": match h.via {
                    HitSource::Text => "text",
                    HitSource::Semantic => "semantic",
                    HitSource::Both => "both",
                },
                "created_at": usage.map(|u| u.created_at.as_str()),
                "age_days": usage.map(|u| round2(u.age_days)),
                "usage": usage.map(|u| json!({
                    "use_count": u.use_count,
                    "recall_hits": u.recall_hits,
                    "traversal_visits": u.traversal_visits,
                    "judge_inclusions": u.judge_inclusions,
                    "last_used_at": u.last_used_at,
                })),
                "mentions": mentions_map.get(&h.id).cloned().unwrap_or_default(),
            })
        })
        .collect();

    let seeds: Vec<String> = hit_ids.iter().take(5).cloned().collect();
    let (context_edges, contradictions) = if hops > 0 && !seeds.is_empty() {
        bidirectional_context(
            c,
            ns,
            &seeds,
            hops,
            p.include_proposed,
            p.include_superseded,
            p.as_of.as_deref(),
            p.layers.as_deref(),
            true,
        )
        .await
    } else {
        (Vec::new(), Vec::new())
    };

    Ok(json!({
        "namespace": ns,
        "mode": mode,
        "hits": hits_json,
        "context_edges": context_edges,
        "contradictions": contradictions,
        "note": "rrf is a rank fusion score, not a probability (D38). Use epistia_check_claim or epistia_reason for judge-calibrated certainty."
    }))
}

// ── 2. epistia_remember ───────────────────────────────────────────────────────

#[derive(Deserialize)]
struct RememberNode {
    kind: String,
    label: String,
    body: String,
    #[serde(default)]
    layer: Option<String>,
    #[serde(default)]
    props: Option<Value>,
}

#[derive(Deserialize)]
struct RememberEdge {
    src: String,
    rel_label: String,
    #[serde(default)]
    rel_body: Option<String>,
    #[serde(default)]
    note: Option<String>,
    #[serde(default)]
    valid_from: Option<String>,
    #[serde(default)]
    valid_until: Option<String>,
    #[serde(default)]
    layer: Option<String>,
    #[serde(default)]
    props: Option<Value>,
    dst: String,
}

#[derive(Deserialize)]
struct RememberArgs {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    reference_date: Option<String>,
    #[serde(default)]
    layer: Option<String>,
    #[serde(default)]
    nodes: Vec<RememberNode>,
    #[serde(default)]
    edges: Vec<RememberEdge>,
    #[serde(default = "default_source_uri")]
    source_uri: String,
    source_text: Option<String>,
    #[serde(default = "default_true")]
    semantic_dedup: bool,
    verify: Option<bool>,
    link_variants: Option<bool>,
}
fn default_source_uri() -> String { "mcp://session".to_string() }

async fn tool_remember(
    state: &McpState,
    args: Value,
    req_db: Option<&str>,
    req_ns: Option<&str>,
) -> Result<Value, String> {
    let p: RememberArgs = serde_json::from_value(args).map_err(|e| format!("invalid args: {e}"))?;
    let (_, db_path, c) = state.resolve_context(req_db, req_ns).await?;
    let ns = c.namespace();

    let text_opt = p
        .text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let has_structured = !p.nodes.is_empty() || !p.edges.is_empty();

    if text_opt.is_some() && has_structured {
        return Err(
            "epistia_remember accepts either `text` (free-text note mode) OR `nodes`/`edges` (structured mode), not both"
                .into(),
        );
    }

    // Spoor 2: free-text memory note mode (`remember_note`)
    if let Some(note_text) = text_opt {
        let path_ref = db_path
            .as_deref()
            .unwrap_or_else(|| std::path::Path::new("epistia.db"));
        let (cfg, fb, cooldown) =
            epistia_ingest::LlmConfig::load_with_fallback(path_ref, c.active_profile());
        let llm = epistia_ingest::build_llm(cfg, fb, cooldown)?;
        let nopts = epistia_ingest::RememberNoteOpts {
            source_uri: p.source_uri,
            reference_date: p.reference_date,
            layer: p.layer.unwrap_or_else(|| DEFAULT_LAYER.to_string()),
            verify: p.verify.unwrap_or(true),
            link_variants: p.link_variants.unwrap_or(true),
            semantic_dedup: p.semantic_dedup,
            ..Default::default()
        };
        let nrep = epistia_ingest::remember_note(&c, llm.as_ref(), &note_text, &nopts).await?;
        let mut resp = serde_json::to_value(&nrep).map_err(|e| e.to_string())?;
        if nrep.report.verified {
            resp["telemetry"] = json!({
                "duration_ms": nrep.report.duration_ms,
                "entail_ms": nrep.report.entail_ms,
                "contradict_ms": nrep.report.contradict_ms,
                "edges_verified": nrep.report.entailments.len(),
                "contradict_checks": nrep.report.contradictions.len(),
            });
        }
        return Ok(resp);
    }

    // Spoor 1: structured mode (`remember_structured`, 0 extra LLM calls)
    if !has_structured {
        return Err("epistia_remember requires either `text` or at least one node/edge".into());
    }
    let nodes_in: Vec<epistia_ingest::RememberNodeInput> = p
        .nodes
        .into_iter()
        .map(|n| epistia_ingest::RememberNodeInput {
            kind: n.kind,
            label: n.label,
            body: n.body,
            layer: n.layer,
            props: n.props,
            quote: None,
        })
        .collect();
    let edges_in: Vec<epistia_ingest::RememberEdgeInput> = p
        .edges
        .into_iter()
        .map(|e| epistia_ingest::RememberEdgeInput {
            src: e.src,
            rel_label: e.rel_label,
            rel_body: e.rel_body,
            note: e.note,
            quote: None,
            valid_from: e.valid_from,
            valid_until: e.valid_until,
            layer: e.layer,
            props: e.props,
            dst: e.dst,
        })
        .collect();

    let verify = p.verify.unwrap_or(false);
    let sopts = epistia_ingest::RememberStructuredOpts {
        layer: p.layer.unwrap_or_else(|| DEFAULT_LAYER.to_string()),
        source_uri: p.source_uri,
        source_text: p.source_text,
        semantic_dedup: p.semantic_dedup,
        verify,
        link_variants: p.link_variants.unwrap_or(false),
        ..Default::default()
    };
    let rep = epistia_ingest::remember_structured(&c, &nodes_in, &edges_in, &sopts).await?;
    if rep.verified {
        eprintln!(
            "epistia-mcp judge tool=epistia_remember ns={ns} total_ms={} entail_ms={} contradict_ms={} edges_verified={} contradictions={}",
            rep.duration_ms,
            rep.entail_ms,
            rep.contradict_ms,
            rep.entailments.len(),
            rep.contradictions.len()
        );
    }
    let mut resp = serde_json::to_value(&rep).map_err(|e| e.to_string())?;
    if rep.verified {
        resp["telemetry"] = json!({
            "duration_ms": rep.duration_ms,
            "entail_ms": rep.entail_ms,
            "contradict_ms": rep.contradict_ms,
            "edges_verified": rep.entailments.len(),
            "contradict_checks": rep.contradictions.len(),
        });
    }
    Ok(resp)
}

// ── 3. epistia_check_claim ────────────────────────────────────────────────────

#[derive(Deserialize)]
struct CheckClaimArgs {
    claim: String,
    #[serde(default = "default_recall_hops")]
    hops: u8,
    margin: Option<f32>,
    as_of: Option<String>,
    known_at: Option<String>,
    layers: Option<Vec<String>>,
}

async fn tool_check_claim(c: &Epistia, args: Value) -> Result<Value, String> {
    let p: CheckClaimArgs = serde_json::from_value(args).map_err(|e| format!("invalid args: {e}"))?;
    let margin = p.margin.unwrap_or_else(|| c.default_margin()).clamp(0.0, 0.5);
    let judge = c.judge_provider().ok_or("no judge configured (cannot verify claims without Kev)")?;
    // D35 atomicity guard up front before touching search
    epistia::reason::atomic_guard(&p.claim).map_err(|e| e.to_string())?;

    let recall_opts = if c.embedder().is_some() {
        RecallOpts::hybrid(10)
    } else {
        RecallOpts::text_only(10)
    }
    .layers_opt(p.layers.clone())
    .as_of_opt(p.as_of.clone())
    .known_at_opt(p.known_at.clone());
    let hits = c.recall(&p.claim, recall_opts).await.map_err(|e| e.to_string())?;
    let mut exact = c
        .find_exact_label_matches(&p.claim, 4)
        .await
        .map_err(|e| e.to_string())?;
    if let Some(ls) = p.layers.as_ref().filter(|l| !l.is_empty()) {
        let eids: Vec<String> = exact.iter().map(|(id, _)| id.clone()).collect();
        if let Ok(enodes) = c.store().nodes_by_ids(c.namespace(), &eids).await {
            let allowed: HashSet<String> = enodes
                .into_iter()
                .filter(|n| ls.iter().any(|l| l.eq_ignore_ascii_case(&n.layer)))
                .filter_map(|n| n.id)
                .collect();
            exact.retain(|(id, _)| allowed.contains(id));
        }
    }
    if hits.is_empty() && exact.is_empty() {
        return Ok(json!({
            "claim": p.claim,
            "epistemic_status": "no_evidence",
            "supported": Value::Null,
            "probability": Value::Null,
            "margin": Value::Null,
            "note": "No relevant nodes were found in this namespace to evaluate the claim."
        }));
    }

    let ns = c.namespace();
    let mut connectivity_json: Option<Value> = None;
    let mut disconnected_multi_entity = false;
    let mut subject_reachable_ids: Option<HashSet<String>> = None;

    if let Some((subj_id, subj_label)) = exact.first() {
        let subj_sub = c
            .expand(
                epistia::ExpandOpts::from(std::slice::from_ref(subj_id))
                    .hops(2)
                    .bidirectional(true)
                    .as_of_opt(p.as_of.clone())
                    .known_at_opt(p.known_at.clone())
                    .layers_opt(p.layers.clone()),
            )
            .await
            .map_err(|e| e.to_string())?;
        let reachable: HashSet<String> = subj_sub.nodes.iter().map(|n| n.id.clone()).collect();

        if exact.len() >= 2 {
            let exact_ids: Vec<String> = exact.iter().map(|(id, _)| id.clone()).collect();
            let exact_labels: Vec<&str> = exact.iter().map(|(_, l)| l.as_str()).collect();
            let conn = c
                .entity_pair_connectivity(&exact_ids)
                .await
                .map_err(|e| e.to_string())?;
            let any_exact_reachable = exact.iter().skip(1).any(|(id, _)| reachable.contains(id));
            disconnected_multi_entity = conn.direct_confirmed_edges.is_empty()
                && conn.shared_source_uris.is_empty()
                && !any_exact_reachable;
            connectivity_json = Some(if disconnected_multi_entity {
                json!({
                    "matched_entities": exact_labels,
                    "connected_in_graph": false,
                    "direct_confirmed_edges": [],
                    "shared_source_documents": [],
                    "note": "No confirmed direct edge and no shared source document links these entities in this graph. Evidence below is scoped to the subject entity to prevent cross-document entity conflation."
                })
            } else {
                json!({
                    "matched_entities": exact_labels,
                    "connected_in_graph": true,
                    "direct_confirmed_edges": conn.direct_confirmed_edges,
                    "shared_source_documents": conn.shared_source_uris,
                })
            });
        } else {
            let subj_lower = subj_label.to_lowercase();
            let mut excluded_unrelated: Vec<String> = Vec::new();
            for h in hits.iter().take(6) {
                if h.id != *subj_id
                    && !reachable.contains(&h.id)
                    && !h.label.to_lowercase().contains(&subj_lower)
                {
                    excluded_unrelated.push(h.label.clone());
                }
            }
            if !excluded_unrelated.is_empty() {
                disconnected_multi_entity = true;
                connectivity_json = Some(json!({
                    "subject_entity": subj_label,
                    "connected_in_graph": false,
                    "unrelated_recall_hits_excluded": excluded_unrelated,
                    "note": "No confirmed graph edge connects the subject entity to the excluded recall hits from other parts of the graph; evidence below is scoped to the subject entity's own neighborhood and sources."
                }));
            }
        }
        subject_reachable_ids = Some(reachable);
    }

    let exact_set: HashSet<String> = if disconnected_multi_entity {
        exact.first().map(|(id, _)| id.clone()).into_iter().collect()
    } else {
        exact.iter().map(|(id, _)| id.clone()).collect()
    };
    let mut seeds: Vec<String> = Vec::new();
    let mut seed_set: HashSet<String> = HashSet::new();
    if disconnected_multi_entity {
        if let Some((subj_id, subj_label)) = exact.first() {
            seed_set.insert(subj_id.clone());
            seeds.push(subj_id.clone());
            let subj_lower = subj_label.to_lowercase();
            for h in &hits {
                if seeds.len() >= 4 {
                    break;
                }
                let in_reach = subject_reachable_ids
                    .as_ref()
                    .is_some_and(|r| r.contains(&h.id));
                if (in_reach || h.label.to_lowercase().contains(&subj_lower))
                    && seed_set.insert(h.id.clone())
                {
                    seeds.push(h.id.clone());
                }
            }
        }
    } else {
        for (id, _) in &exact {
            if seed_set.insert(id.clone()) {
                seeds.push(id.clone());
            }
        }
        for h in &hits {
            if seeds.len() >= 6 {
                break;
            }
            if seed_set.insert(h.id.clone()) {
                seeds.push(h.id.clone());
            }
        }
    }
    let (mut ctx_edges, contradictions) = if p.hops > 0 {
        bidirectional_context(
            c,
            ns,
            &seeds,
            p.hops.min(3),
            false,
            false,
            p.as_of.as_deref(),
            p.layers.as_deref(),
            false,
        )
        .await
    } else {
        (Vec::new(), Vec::new())
    };
    ctx_edges.sort_by_key(|e| {
        let s = e["src"].as_str().unwrap_or("");
        let d = e["dst"].as_str().unwrap_or("");
        let se = exact_set.contains(s);
        let de = exact_set.contains(d);
        let ss = seed_set.contains(s);
        let ds = seed_set.contains(d);
        if se && de {
            0u8
        } else if se || de {
            1
        } else if ss && ds {
            2
        } else if ss || ds {
            3
        } else {
            4
        }
    });
    ctx_edges.truncate(32);

    let mut node_id_set: HashSet<String> = seeds.iter().cloned().collect();
    if !disconnected_multi_entity {
        for h in hits.iter().take(6) {
            node_id_set.insert(h.id.clone());
        }
    }
    for e in &ctx_edges {
        if let Some(s) = e["src"].as_str() { node_id_set.insert(s.to_string()); }
        if let Some(d) = e["dst"].as_str() { node_id_set.insert(d.to_string()); }
    }
    let all_node_ids: Vec<String> = node_id_set.into_iter().collect();
    let nodes = c.store().nodes_by_ids(ns, &all_node_ids).await.map_err(|e| e.to_string())?;
    let node_jsons: Vec<Value> = nodes
        .iter()
        .map(|n| json!({"label": n.label, "kind": n.kind, "body": n.body}))
        .collect();
    let edge_jsons: Vec<Value> = ctx_edges
        .iter()
        .map(|e| {
            let sl = e["src_label"].as_str().unwrap_or("");
            let rl = e["relation"].as_str().unwrap_or("");
            let dl = e["dst_label"].as_str().unwrap_or("");
            let mut obj = json!({
                "triple": format!("{sl} --[{rl}]--> {dl}"),
                "src_label": sl,
                "rel_label": rl,
                "dst_label": dl,
                "rel_body": e["rel_body"],
                "status": e["status"],
            });
            if let Some(note) = e.get("note").filter(|v| !v.is_null()) {
                obj["note"] = note.clone();
            }
            obj
        })
        .collect();
    let spans = c
        .store()
        .source_spans_for_nodes(ns, &seeds, CLAIM_SPAN_MARGIN_CHARS)
        .await
        .map_err(|e| e.to_string())?;
    let source_jsons: Vec<Value> = spans
        .iter()
        .take(6)
        .map(|s| {
            let text = truncate_span(&s.text, MAX_CLAIM_SPAN_CHARS);
            json!({"uri": s.uri, "char_start": s.char_start, "char_end": s.char_end, "text": text})
        })
        .collect();

    let open_contradictions: Vec<Value> = contradictions
        .into_iter()
        .filter(|ct| !ct["resolved"].as_bool().unwrap_or(false))
        .take(8)
        .collect();

    let mut state_obj = serde_json::Map::new();
    if let Some(conn_v) = connectivity_json {
        state_obj.insert("entity_connectivity".into(), conn_v);
    }
    state_obj.insert("nodes".into(), json!(node_jsons));
    state_obj.insert("edges".into(), json!(edge_jsons));
    if !source_jsons.is_empty() {
        state_obj.insert("sources".into(), json!(source_jsons));
    }
    if !open_contradictions.is_empty() {
        state_obj.insert("open_contradictions".into(), json!(open_contradictions));
    }
    let mut state = Value::Object(state_obj);

    let mut questions = epistia::Questions::new().noul(
        "claim",
        format!(
            "Judging ONLY from the state text (without conflating different systems or entities), is this exact statement supported? \"{}\"",
            p.claim
        ),
    );
    // Single-pass relevance check (C1): ask Kev whether each open contradiction in the
    // neighborhood directly conflicts with this claim, so unrelated hub conflicts do not
    // falsely mark an unrelated claim as `conflicting`.
    for (idx, ct) in open_contradictions.iter().enumerate() {
        let ta = ct["edge_a"]["triple"].as_str().unwrap_or("");
        let ba = ct["edge_a"]["note"]
            .as_str()
            .or_else(|| ct["edge_a"]["rel_body"].as_str())
            .unwrap_or("");
        let tb = ct["edge_b"]["triple"].as_str().unwrap_or("");
        let bb = ct["edge_b"]["note"]
            .as_str()
            .or_else(|| ct["edge_b"]["rel_body"].as_str())
            .unwrap_or("");
        questions = questions.noul(
            format!("conflict_{idx}"),
            format!(
                "Does the contradiction between ({ta}: {ba}) and ({tb}: {bb}) directly affect or conflict with the claim \"{}\"?",
                p.claim
            ),
        );
    }

    // Fit state + questions inside Kev's discovered state budget (D31) by trimming
    // trailing source spans if full-document spans exceed the budget.
    if let Ok(caps) = judge.caps().await {
        let budget = epistia::judge::budget::state_budget(&caps);
        let q_len = questions.serialized_len();
        loop {
            if state.to_string().len() + q_len <= budget {
                break;
            }
            let popped = state
                .get_mut("sources")
                .and_then(Value::as_array_mut)
                .and_then(|arr| arr.pop())
                .is_some();
            if !popped {
                break;
            }
        }
    }
    let retained_source_spans = state
        .get("sources")
        .and_then(Value::as_array)
        .map(|a| a.len())
        .unwrap_or(0);

    let opts = ReasonOpts { margin, ..Default::default() };
    let t0 = std::time::Instant::now();
    let jud = epistia::reason::ask_logged(c.store(), judge.as_ref(), ns, &state, &questions, &opts)
        .await
        .map_err(|e| e.to_string())?;
    let total_ms = t0.elapsed().as_millis() as u64;
    let call_stat = epistia::reason::call_stats_for(&state, questions.qtype_label(), &jud);
    let telemetry = log_judge_telemetry("epistia_check_claim", ns, &[call_stat], total_ms);
    let a = jud.answers.get("claim").ok_or("claim answer missing")?;
    let p_true = a.probabilities.get("true").copied().unwrap_or(0.0);
    let supported_bool = matches!(a.value, AnswerValue::Bool(true));

    let mut direct_contradictions = Vec::new();
    let mut related_contradictions = Vec::new();
    for (idx, mut ct) in open_contradictions.into_iter().enumerate() {
        let qid = format!("conflict_{idx}");
        if let Some(ca) = jud.answers.get(&qid) {
            let rel_p = ca.probabilities.get("true").copied().unwrap_or(0.0);
            if let Some(obj) = ct.as_object_mut() {
                obj.insert("relevance_p".into(), json!(rel_p));
                obj.insert("relevance_gate".into(), json!(gate_str(ca.gate)));
            }
            if matches!(ca.value, AnswerValue::Bool(true)) && ca.gate == Gate::Accepted {
                direct_contradictions.push(ct);
            } else {
                related_contradictions.push(ct);
            }
        } else {
            related_contradictions.push(ct);
        }
    }

    // Honest epistemic status: reflect true certainty, never mask direct conflicts or below-margin splits
    let epistemic_status = if !direct_contradictions.is_empty() {
        "conflicting"
    } else if a.gate == Gate::BelowMargin {
        "uncertain"
    } else if supported_bool {
        "supported"
    } else {
        "refuted"
    };

    Ok(json!({
        "claim": p.claim,
        "epistemic_status": epistemic_status,
        "supported": if a.gate == Gate::Accepted && direct_contradictions.is_empty() { json!(supported_bool) } else { Value::Null },
        "raw_lean": supported_bool,
        "p_true": p_true,
        "probability": a.probability,
        "margin": a.margin,
        "margin_threshold": margin,
        "gate": gate_str(a.gate),
        "decision_id": jud.decision_id,
        "evidence_node_count": node_jsons.len(),
        "evidence_edge_count": ctx_edges.len(),
        "source_span_count": retained_source_spans,
        "contradictions": direct_contradictions,
        "related_contradictions": related_contradictions,
        "telemetry": telemetry,
        "motivation_hint": if epistemic_status == "uncertain" || epistemic_status == "conflicting" {
            Some("Call epistia_explain_uncertainty with this decision_id to get the structured motivation for the uncertainty.")
        } else {
            None
        }
    }))
}

// ── 4. epistia_reason ─────────────────────────────────────────────────────────

#[derive(Deserialize)]
struct ReasonArgs {
    query: String,
    kind: Option<String>,
    #[serde(default = "default_funnel")]
    funnel: usize,
    #[serde(default = "default_reason_hops")]
    hops: u8,
    margin: Option<f32>,
    #[serde(default = "default_top_k")]
    top_k: usize,
    #[serde(default = "default_min_probability")]
    min_probability: f32,
    as_of: Option<String>,
    known_at: Option<String>,
    layers: Option<Vec<String>>,
}
fn default_funnel() -> usize { 25 }
fn default_reason_hops() -> u8 { 1 }
fn default_top_k() -> usize { 3 }
fn default_min_probability() -> f32 { 0.05 }

async fn tool_reason(c: &Epistia, args: Value) -> Result<Value, String> {
    let p: ReasonArgs = serde_json::from_value(args).map_err(|e| format!("invalid args: {e}"))?;
    let top_k = p.top_k.clamp(1, 10);
    let min_prob = p.min_probability.clamp(0.0, 1.0);
    let margin = p.margin.unwrap_or_else(|| c.default_margin()).clamp(0.0, 0.5);
    let opts = ReasonOpts {
        margin,
        as_of: p.as_of.clone(),
        known_at: p.known_at.clone(),
        layers: p.layers.clone(),
        ..Default::default()
    };
    let t0 = std::time::Instant::now();
    let ra = c
        .reason_with_kind(
            &p.query,
            opts,
            p.funnel.clamp(1, 100),
            p.hops.clamp(1, 4),
            p.kind.as_deref(),
        )
        .await
        .map_err(|e| e.to_string())?;
    let total_ms = t0.elapsed().as_millis() as u64;
    let telemetry = log_judge_telemetry("epistia_reason", c.namespace(), &ra.call_stats, total_ms);

    let winner_id = match &ra.answer.value {
        AnswerValue::Choice(s) => s.clone(),
        _ => String::new(),
    };

    let effective_p = ra.effective_probability();
    let relies_on_tentative = ra.relies_on_tentative();

    let epistemic_status = if winner_id == "none" {
        if ra.answer.gate == Gate::Accepted { "none_relevant" } else { "uncertain" }
    } else if ra.answer.gate == Gate::BelowMargin {
        "uncertain"
    } else if relies_on_tentative {
        "tentative"
    } else {
        "confident"
    };

    let p_none = ra.answer.probabilities.get("none").copied().unwrap_or(0.0);
    let mut ranked_probs: Vec<(&String, &f32)> = ra.answer.probabilities.iter().collect();
    ranked_probs.sort_by(|a, b| b.1.total_cmp(a.1));

    // Build top_answers: up to `top_k` substantive (non-"none") candidates above `min_prob`,
    // always retaining rank #1 when a substantive candidate won.
    let mut selected_ids: Vec<(String, f32)> = Vec::new();
    for (id, &prob) in &ranked_probs {
        if id.as_str() == "none" {
            continue;
        }
        if selected_ids.len() >= top_k {
            break;
        }
        let is_winner = id.as_str() == winner_id.as_str();
        if prob >= min_prob || (is_winner && selected_ids.is_empty()) {
            selected_ids.push(((*id).clone(), prob));
        }
    }

    let mut fetch_ids: Vec<String> = selected_ids.iter().map(|(id, _)| id.clone()).collect();
    if winner_id != "none" && !winner_id.is_empty() && !fetch_ids.contains(&winner_id) {
        fetch_ids.push(winner_id.clone());
    }
    let loaded_nodes: HashMap<String, Node> = if fetch_ids.is_empty() {
        HashMap::new()
    } else {
        c.store()
            .nodes_by_ids(c.namespace(), &fetch_ids)
            .await
            .unwrap_or_default()
            .into_iter()
            .filter_map(|n| n.id.clone().map(|id| (id, n)))
            .collect()
    };

    let winner_node = loaded_nodes.get(&winner_id);
    let top_answers: Vec<Value> = selected_ids
        .into_iter()
        .enumerate()
        .map(|(i, (id, prob))| {
            if let Some(n) = loaded_nodes.get(&id) {
                json!({
                    "rank": i + 1,
                    "id": n.id,
                    "label": n.label,
                    "kind": n.kind,
                    "body": n.body,
                    "probability": prob,
                })
            } else {
                let label = ra
                    .hits
                    .iter()
                    .find(|h| h.id == id)
                    .map(|h| h.label.clone())
                    .unwrap_or_else(|| id.clone());
                json!({
                    "rank": i + 1,
                    "id": id,
                    "label": label,
                    "kind": Value::Null,
                    "body": Value::Null,
                    "probability": prob,
                })
            }
        })
        .collect();

    let top_candidates: Vec<Value> = ranked_probs
        .into_iter()
        .take(8)
        .map(|(id, prob)| {
            let label = if id == "none" {
                "none".to_string()
            } else {
                ra.hits.iter().find(|h| &h.id == id).map(|h| h.label.clone()).unwrap_or_else(|| id.clone())
            };
            json!({"id": id, "label": label, "probability": prob})
        })
        .collect();

    Ok(json!({
        "query": p.query,
        "epistemic_status": epistemic_status,
        "top_answers": top_answers,
        "top_k": top_k,
        "min_probability": min_prob,
        "winner": winner_node.map(|n| json!({"id": n.id, "label": n.label, "kind": n.kind, "body": n.body})),
        "winner_id": winner_id,
        "probability": ra.answer.probability,
        "effective_probability": effective_p,
        "min_edge_p": ra.provenance.min_edge_p,
        "tentative_edge_ids": ra.provenance.tentative_edge_ids,
        "p_none": p_none,
        "margin": ra.answer.margin,
        "margin_threshold": margin,
        "gate": gate_str(ra.answer.gate),
        "top_candidates": top_candidates,
        "funnel_pruned": !ra.pruned.is_empty(),
        "pruned_count": ra.pruned.len(),
        "pruned_ids": ra.pruned,
        "rounds": ra.rounds,
        "judge_calls": ra.round_decisions.len(),
        "round_decision_ids": ra.round_decisions,
        "decision_id": ra.provenance.decision_id,
        "state_sha256": ra.provenance.state_sha256,
        "telemetry": telemetry,
    }))
}

// ── 5. epistia_explain_uncertainty ────────────────────────────────────────────

#[derive(Deserialize)]
struct ExplainArgs {
    decision_id: Option<String>,
    edge_id: Option<String>,
    node_id: Option<String>,
    #[serde(default)]
    motivate: bool,
}

async fn tool_explain_uncertainty(
    state: &McpState,
    args: Value,
    req_db: Option<&str>,
    req_ns: Option<&str>,
) -> Result<Value, String> {
    let p: ExplainArgs = serde_json::from_value(args).map_err(|e| format!("invalid args: {e}"))?;
    if p.decision_id.is_none() && p.edge_id.is_none() && p.node_id.is_none() {
        return Err("provide at least one of decision_id, edge_id, or node_id".into());
    }

    let (_, db_path, c_arc) = state.resolve_context(req_db, req_ns).await?;
    let c = c_arc.as_ref();
    let ns = c.namespace();
    let mut reasons: Vec<String> = Vec::new();
    let mut decision_info = Value::Null;
    let mut decision_state_for_llm = Value::Null;
    let mut edge_info = Value::Null;
    let mut node_info = Value::Null;
    let mut related_edge_ids: Vec<String> = Vec::new();
    let mut related_node_ids: Vec<String> = Vec::new();

    if let Some(did) = &p.decision_id {
        let Some(rec) = c.store().get_decision(did).await.map_err(|e| e.to_string())? else {
            return Err(format!("decision {did} not found"));
        };
        let (qtype, model, req_raw, resp_raw, created_at) =
            (rec.qtype, rec.model, rec.request, rec.response, rec.created_at);
        let req_v: Value = serde_json::from_str(&req_raw).unwrap_or(Value::Null);
        let resp_v: Value = serde_json::from_str(&resp_raw).unwrap_or(Value::Null);
        if p.motivate {
            decision_state_for_llm = req_v.clone();
        }
        let sources_count = req_v
            .get("state")
            .and_then(|s| s.get("sources"))
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        if sources_count == 0 {
            reasons.push("No source-text provenance spans were present in the judge state; judgement relied only on node bodies/edges.".into());
        }
        if let Some(edges) = req_v.get("state").and_then(|s| s.get("edges")).and_then(|v| v.as_array()) {
            for e in edges {
                if let Some(eid) = e.get("id").and_then(|v| v.as_str()) {
                    related_edge_ids.push(eid.to_string());
                }
            }
        }
        if let Some(nodes) = req_v.get("state").and_then(|s| s.get("nodes")).and_then(|v| v.as_array()) {
            for n in nodes {
                if let Some(nid) = n.get("id").and_then(|v| v.as_str()) {
                    related_node_ids.push(nid.to_string());
                }
            }
        }

        // Inspect each answer in the logged response for split probabilities / close runner-ups / high `none`
        let gate_margin = c.default_margin() as f64;
        let mut answer_summaries = Vec::new();
        if let Some(ans_map) = resp_v.get("answers").and_then(|a| a.as_object()) {
            for (qid, raw) in ans_map {
                let kind = raw.get("type").and_then(|t| t.as_str()).unwrap_or("");
                if kind == "noul" {
                    if let Some(p_true) = raw.get("noul").and_then(|v| v.as_f64()) {
                        let margin = (p_true - 0.5).abs();
                        if margin < gate_margin {
                            reasons.push(format!(
                                "Question '{qid}' is near 50/50 (p_true={p_true:.3}, margin={margin:.3} < {gate_margin:.2}): evidence is split or inconclusive."
                            ));
                        }
                        answer_summaries.push(json!({"question": qid, "type": "noul", "p_true": p_true, "margin": margin}));
                    }
                } else if kind == "choice" {
                    let winner = raw.get("choice").and_then(|v| v.as_str()).unwrap_or("");
                    if let Some(probs) = raw.get("probabilities").and_then(|v| v.as_object()) {
                        let mut sorted: Vec<(&String, f64)> = probs
                            .iter()
                            .filter_map(|(k, v)| v.as_f64().map(|f| (k, f)))
                            .collect();
                        sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
                        let p1 = sorted.first().map(|x| x.1).unwrap_or(0.0);
                        let p2 = sorted.get(1).map(|x| x.1).unwrap_or(0.0);
                        let runner = sorted.get(1).map(|x| x.0.as_str()).unwrap_or("—");
                        let gap = p1 - p2;
                        let p_none = probs.get("none").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        if gap < gate_margin {
                            reasons.push(format!(
                                "Question '{qid}' has a close runner-up: '{winner}' ({p1:.3}) vs '{runner}' ({p2:.3}), gap={gap:.3} < {gate_margin:.2}."
                            ));
                        }
                        if p_none >= 0.25 {
                            reasons.push(format!(
                                "Question '{qid}' assigns substantial probability to 'none' ({p_none:.3}), indicating candidates may not fully answer the query."
                            ));
                        }
                        answer_summaries.push(json!({
                            "question": qid, "type": "choice", "winner": winner,
                            "p_winner": p1, "runner_up": runner, "p_runner_up": p2,
                            "gap": gap, "p_none": p_none
                        }));
                    }
                }
            }
        }
        let state_bytes = req_v
            .get("state")
            .map(|s| s.to_string().len())
            .unwrap_or(0);
        let input_tokens = resp_v
            .get("usage")
            .and_then(|u| u.get("input_tokens"))
            .and_then(Value::as_u64);
        decision_info = json!({
            "id": did, "qtype": qtype, "model": model, "created_at": created_at,
            "request_bytes": req_raw.len(),
            "state_bytes": state_bytes,
            "input_tokens": input_tokens,
            "source_spans_in_state": sources_count, "answers": answer_summaries
        });
    }

    if let Some(eid) = &p.edge_id {
        related_edge_ids.push(eid.clone());
        if let Some(e) = c.store().get_edge(ns, eid).await.map_err(|er| er.to_string())? {
            related_node_ids.push(e.src.clone());
            related_node_ids.push(e.dst.clone());
            let margin = e.judge_p.map(|p| (p - 0.5).abs());
            let ev_val: Option<Value> = e
                .evidence
                .as_deref()
                .and_then(|s| serde_json::from_str(s).ok());
            if e.status == "proposed" && e.judge_p.is_none() {
                reasons.push(format!("Edge {eid} is still proposed and has never been judged."));
            } else if matches!(e.status.as_str(), "tentative" | "proposed") {
                reasons.push(format!(
                    "Edge {eid} is `{}` because judge_p={:.3} (margin {:.3}) fell below the decision gate.",
                    e.status,
                    e.judge_p.unwrap_or(0.5),
                    margin.unwrap_or(0.0)
                ));
            } else if e.status == "superseded" {
                let by = ev_val
                    .as_ref()
                    .and_then(|v| v.get("superseded").and_then(|s| s.get("by")).and_then(Value::as_str))
                    .unwrap_or("newer edge");
                let at = ev_val
                    .as_ref()
                    .and_then(|v| v.get("superseded").and_then(|s| s.get("at")).and_then(Value::as_str))
                    .unwrap_or("unknown time");
                let why = ev_val
                    .as_ref()
                    .and_then(|v| v.get("superseded").and_then(|s| s.get("reason")).and_then(Value::as_str));
                let suffix = why.map(|r| format!(" (reason: {r})")).unwrap_or_default();
                reasons.push(format!(
                    "Edge {eid} is historical (`superseded` by {by} at {at}){suffix} and is excluded from active reasoning."
                ));
            }
            let eu = c.store().edge_usage_stats(ns, std::slice::from_ref(eid)).await;
            let usage = eu.get(eid);
            let corr_map = c
                .store()
                .edge_evidence_for_edges(ns, std::slice::from_ref(eid))
                .await
                .unwrap_or_default();
            let corroborations: Vec<Value> = corr_map
                .get(eid)
                .map(|rows| {
                    rows.iter()
                        .map(|r| {
                            json!({
                                "source_id": r.source_id,
                                "source_uri": r.source_uri,
                                "section": r.section,
                                "quote": r.quote,
                                "note": r.note,
                                "judge_p": r.judge_p,
                                "decision_id": r.decision_id,
                                "judged_at": r.judged_at,
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            let certainty = epistia::edge_certainty_band(&e.status, e.judge_p, c.min_tentative_p());
            if corroborations.len() >= 2 {
                let judged_ps: Vec<String> = corroborations
                    .iter()
                    .filter_map(|v| v["judge_p"].as_f64().map(|p| format!("{p:.3}")))
                    .collect();
                if !judged_ps.is_empty() {
                    reasons.push(format!(
                        "Edge {eid} is corroborated across {} distinct sources (per-source p=[{}], alpha={:.2} -> effective judge_p={:.3}, band={certainty}).",
                        corroborations.len(),
                        judged_ps.join(", "),
                        c.corroboration_alpha(),
                        e.judge_p.unwrap_or(0.5),
                    ));
                }
            } else if corroborations.len() == 1 && matches!(e.status.as_str(), "tentative" | "proposed") {
                reasons.push(format!(
                    "Edge {eid} currently has evidence from only 1 source (band={certainty}); corroboration from an independent source can promote it automatically."
                ));
            }
            edge_info = json!({
                "id": e.id, "src": e.src, "dst": e.dst, "rel_id": e.rel_id,
                "status": e.status, "certainty": certainty,
                "judge_p": e.judge_p, "margin": margin,
                "source_count": corroborations.len(),
                "corroboration_alpha": c.corroboration_alpha(),
                "min_tentative_p": c.min_tentative_p(),
                "corroborations": corroborations,
                "evidence": ev_val,
                "created_at": usage.map(|u| u.created_at.as_str()),
                "age_days": usage.map(|u| round2(u.age_days)),
                "usage": usage.map(|u| json!({
                    "use_count": u.use_count,
                    "traversal_visits": u.traversal_visits,
                    "judge_inclusions": u.judge_inclusions,
                    "last_used_at": u.last_used_at,
                })),
            });
        } else {
            return Err(format!("edge {eid} not found in namespace {ns}"));
        }
    }

    if let Some(nid) = &p.node_id {
        related_node_ids.push(nid.clone());
        if let Some(n) = c.store().get_node(ns, nid).await.map_err(|er| er.to_string())? {
            let (ctx_edges, _) = bidirectional_context(c, ns, std::slice::from_ref(nid), 1, true, true, None, None, false).await;
            let proposed_cnt = ctx_edges.iter().filter(|e| e["status"] == "proposed").count();
            let tentative_cnt = ctx_edges.iter().filter(|e| e["status"] == "tentative").count();
            let superseded_cnt = ctx_edges.iter().filter(|e| e["status"] == "superseded").count();
            for e in &ctx_edges {
                if let Some(eid) = e["id"].as_str() {
                    related_edge_ids.push(eid.to_string());
                }
            }
            if tentative_cnt > 0 {
                reasons.push(format!("Node '{}' has {tentative_cnt} tentative (below-margin) connected edge(s).", n.label));
            }
            if proposed_cnt > 0 {
                reasons.push(format!("Node '{}' has {proposed_cnt} unjudged (proposed) connected edge(s).", n.label));
            }
            if superseded_cnt > 0 {
                reasons.push(format!("Node '{}' has {superseded_cnt} superseded historical edge(s).", n.label));
            }
            let nu = c.store().node_usage_stats(ns, std::slice::from_ref(nid)).await;
            let usage = nu.get(nid);
            node_info = json!({
                "id": n.id, "label": n.label, "kind": n.kind, "body": n.body,
                "connected_edges": ctx_edges.len(),
                "tentative_edges": tentative_cnt,
                "proposed_edges": proposed_cnt,
                "superseded_edges": superseded_cnt,
                "created_at": usage.map(|u| u.created_at.as_str()),
                "age_days": usage.map(|u| round2(u.age_days)),
                "usage": usage.map(|u| json!({
                    "use_count": u.use_count,
                    "recall_hits": u.recall_hits,
                    "traversal_visits": u.traversal_visits,
                    "judge_inclusions": u.judge_inclusions,
                    "last_used_at": u.last_used_at,
                })),
            });
        } else {
            return Err(format!("node {nid} not found in namespace {ns}"));
        }
    }

    // Check contradictions & provenance across all involved edges/nodes
    related_edge_ids.sort();
    related_edge_ids.dedup();
    related_node_ids.sort();
    related_node_ids.dedup();

    let all_contradictions = contradictions_for_edges(c, &related_edge_ids).await;
    let (resolved_contradictions, open_contradictions): (Vec<Value>, Vec<Value>) = all_contradictions
        .into_iter()
        .partition(|ct| ct["resolved"].as_bool().unwrap_or(false));
    if !open_contradictions.is_empty() {
        reasons.push(format!(
            "{} open contradiction(s) involve the inspected evidence — conflicting claims coexist with timestamps below.",
            open_contradictions.len()
        ));
    }

    let mentions = mentions_for_nodes(c, &related_node_ids).await;
    let nodes_without_provenance = related_node_ids
        .iter()
        .filter(|id| mentions.get(*id).map(|v| v.is_empty()).unwrap_or(true))
        .count();
    if !related_node_ids.is_empty() && nodes_without_provenance == related_node_ids.len() {
        reasons.push("None of the involved nodes have recorded source provenance (`mention` rows).".into());
    }

    if reasons.is_empty() {
        reasons.push("No structural uncertainty flags detected (margins cleared the gate and no open contradictions remain).".into());
    }

    let mut out = json!({
        "namespace": ns,
        "uncertainty_reasons": reasons,
        "decision": decision_info,
        "edge": edge_info,
        "node": node_info,
        "contradictions": open_contradictions,
        "resolved_contradictions": resolved_contradictions,
        "provenance_mentions": mentions,
    });

    if p.motivate {
        let (llm_cfg, fb_cfg, cooldown) =
            epistia_ask::LlmConfig::load_with_fallback(db_path.as_deref(), c.active_profile());
        match epistia_ask::build_llm(llm_cfg, fb_cfg, cooldown) {
            Ok(llm) => {
                let mut llm_ctx = out.clone();
                if !decision_state_for_llm.is_null() {
                    llm_ctx["logged_decision_request"] = decision_state_for_llm;
                }
                match epistia_ask::motivate_score(llm.as_ref(), &llm_ctx).await {
                    Ok(text) => {
                        out["motivation"] = json!({
                            "text": text,
                            "model": llm.model(),
                        });
                    }
                    Err(e) => {
                        out["motivation_error"] = json!(e);
                    }
                }
            }
            Err(e) => {
                out["motivation_error"] = json!(e);
            }
        }
    }

    Ok(out)
}

// ── 6. epistia_resolve ────────────────────────────────────────────────────────

#[derive(Deserialize)]
struct ResolveArgs {
    action: String,
    contradiction_id: Option<String>,
    winner_edge_id: Option<String>,
    #[serde(default)]
    keep_both: bool,
    #[serde(default = "default_loser_status")]
    loser_status: String,
    old_edge_id: Option<String>,
    new_edge_id: Option<String>,
    replacement: Option<RememberEdge>,
    edge_id: Option<String>,
    node_id: Option<String>,
    node_label: Option<String>,
    alias_id: Option<String>,
    canonical_id: Option<String>,
    label: Option<String>,
    body: Option<String>,
    kind: Option<String>,
    props: Option<Value>,
    merge_props: Option<Value>,
    #[serde(default)]
    clear_props: bool,
    reason: Option<String>,
    #[serde(default = "default_resolve_uri")]
    source_uri: String,
    source_text: Option<String>,
}
fn default_loser_status() -> String { "superseded".to_string() }
fn default_resolve_uri() -> String { "mcp://session/resolve".to_string() }

async fn tool_resolve(c: &Epistia, args: Value) -> Result<Value, String> {
    let p: ResolveArgs = serde_json::from_value(args).map_err(|e| format!("invalid args: {e}"))?;
    let ns = c.namespace();
    let reason = p.reason.as_deref().filter(|s| !s.trim().is_empty());

    match p.action.as_str() {
        "resolve_contradiction" => {
            let cid = p
                .contradiction_id
                .as_deref()
                .ok_or("resolve_contradiction requires contradiction_id")?;
            let loser_status = match p.loser_status.as_str() {
                "superseded" => EdgeStatus::Superseded,
                "rejected" => EdgeStatus::Rejected,
                other => return Err(format!("invalid loser_status '{other}'; use 'superseded' or 'rejected'")),
            };
            let winner = if p.keep_both {
                None
            } else {
                Some(
                    p.winner_edge_id
                        .as_deref()
                        .ok_or("resolve_contradiction requires winner_edge_id (or keep_both=true)")?,
                )
            };
            let (ea, eb) = c
                .resolve_contradiction(cid, winner, loser_status, reason)
                .await
                .map_err(|e| e.to_string())?;
            Ok(json!({
                "namespace": ns,
                "action": "resolve_contradiction",
                "contradiction_id": cid,
                "resolved": true,
                "keep_both": p.keep_both,
                "winner_edge_id": winner,
                "loser_status": if p.keep_both { Value::Null } else { json!(loser_status.as_str()) },
                "edge_a": ea,
                "edge_b": eb,
                "reason": reason,
            }))
        }
        "supersede" => {
            let old_id = p
                .old_edge_id
                .as_deref()
                .ok_or("supersede requires old_edge_id")?;
            let new_id = if let Some(id) = p.new_edge_id {
                id
            } else if let Some(rep) = p.replacement {
                let src_id = c
                    .find_entity(&rep.src, None)
                    .await
                    .map_err(|e| e.to_string())?
                    .ok_or_else(|| format!("replacement.src '{}' not found in namespace {ns}", rep.src))?;
                let dst_id = c
                    .find_entity(&rep.dst, None)
                    .await
                    .map_err(|e| e.to_string())?
                    .ok_or_else(|| format!("replacement.dst '{}' not found in namespace {ns}", rep.dst))?;
                let explicit_body = rep.rel_body.as_deref().map(str::trim).filter(|s| !s.is_empty());
                let resolved_body = explicit_body.unwrap_or_else(|| rep.rel_label.trim());
                let note = rep
                    .note
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from);
                let payload = p.source_text.clone().unwrap_or_else(|| {
                    let detail = note.as_deref().unwrap_or(resolved_body);
                    format!(
                        "{} —[{} ({})]→ {} (supersedes {})",
                        rep.src, rep.rel_label, detail, rep.dst, old_id
                    )
                });
                let sid = c
                    .add_source(&p.source_uri, Some("text/plain"), &payload)
                    .await
                    .map_err(|e| e.to_string())?;
                let rel_id = match c
                    .find_relation(rep.rel_label.trim(), explicit_body)
                    .await
                    .map_err(|e| e.to_string())?
                {
                    Some(existing) => existing,
                    None => {
                        let rel_node = Node::new("relation", rep.rel_label.trim(), resolved_body)
                            .source_id(&sid);
                        c.add_node(rel_node).await.map_err(|e| e.to_string())?
                    }
                };
                let span_end = payload.len() as i64;
                let _ = c.add_mention(&src_id, &sid, 0, span_end).await;
                let _ = c.add_mention(&dst_id, &sid, 0, span_end).await;
                let mut edge = Edge {
                    status: EdgeStatus::Confirmed,
                    valid_from: rep.valid_from.clone(),
                    valid_until: rep.valid_until.clone(),
                    ..Edge::proposed(&src_id, &rel_id, &dst_id)
                };
                if let Some(n) = note {
                    edge.evidence = Some(json!({"note": n}).to_string());
                }
                c.add_edge(edge).await.map_err(|e| e.to_string())?
            } else {
                return Err("supersede requires either new_edge_id or replacement".into());
            };
            c.supersede_edge(old_id, &new_id, reason)
                .await
                .map_err(|e| e.to_string())?;
            Ok(json!({
                "namespace": ns,
                "action": "supersede",
                "old_edge_id": old_id,
                "old_status": "superseded",
                "new_edge_id": new_id,
                "new_status": "confirmed",
                "reason": reason,
            }))
        }
        "confirm_edge" | "reject_edge" => {
            let eid = p
                .edge_id
                .as_deref()
                .ok_or("confirm_edge/reject_edge requires edge_id")?;
            let status = if p.action == "confirm_edge" {
                EdgeStatus::Confirmed
            } else {
                EdgeStatus::Rejected
            };
            let ok = c
                .review_edge(eid, status, reason)
                .await
                .map_err(|e| e.to_string())?;
            if !ok {
                return Err(format!("edge {eid} not found in namespace {ns}"));
            }
            Ok(json!({
                "namespace": ns,
                "action": p.action,
                "edge_id": eid,
                "status": status.as_str(),
                "reason": reason,
            }))
        }
        "update_node" => {
            let nid = if let Some(id) = p.node_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                id.to_string()
            } else if let Some(lbl) = p.node_label.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                c.find_entity(lbl, None)
                    .await
                    .map_err(|e| e.to_string())?
                    .ok_or_else(|| format!("node '{lbl}' not found in namespace {ns}"))?
            } else {
                return Err("update_node requires either node_id or node_label".into());
            };
            let new_label = p.label.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(String::from);
            let new_body = p.body.as_deref().map(str::trim).map(String::from);
            let new_kind = p.kind.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(String::from);
            if p.props.is_some() && p.merge_props.is_some() {
                return Err("update_node accepts either props or merge_props, not both".into());
            }
            if p.clear_props && (p.props.is_some() || p.merge_props.is_some()) {
                return Err("update_node cannot combine clear_props with props or merge_props".into());
            }
            let props_patch = if p.clear_props {
                Some(epistia::PropsPatch::Replace(None))
            } else if let Some(mp) = p.merge_props {
                epistia::validate_props_object(&mp).map_err(|e| e.to_string())?;
                Some(epistia::PropsPatch::Merge(mp))
            } else if let Some(rp) = p.props {
                epistia::validate_props_object(&rp).map_err(|e| e.to_string())?;
                Some(epistia::PropsPatch::Replace(Some(rp)))
            } else {
                None
            };
            if new_label.is_none() && new_body.is_none() && new_kind.is_none() && props_patch.is_none() {
                return Err("update_node requires at least one of label, body, kind, props, merge_props, or clear_props".into());
            }
            if matches!(new_kind.as_deref(), Some("relation" | "label")) {
                return Err("update_node cannot convert a node into metanode kind 'relation' or 'label'".into());
            }
            let existing = c
                .store()
                .get_node(ns, &nid)
                .await
                .map_err(|e| e.to_string())?
                .ok_or_else(|| format!("node {nid} not found in namespace {ns}"))?;
            let text_changed = new_label.as_deref().is_some_and(|l| l != existing.label)
                || new_body.as_deref().is_some_and(|b| b != existing.body);
            let update = NodeUpdate {
                label: new_label.clone(),
                body: new_body.clone(),
                kind: new_kind.clone(),
                slug: epistia::SlugPatch::Keep,
                props: props_patch,
                ..Default::default()
            };
            let before_bundle = if let Ok(app) = c.app() {
                app.capture_graph_bundle(std::slice::from_ref(&nid), &[])
                    .await
                    .ok()
            } else {
                None
            };
            c.update_node(&nid, update).await.map_err(|e| e.to_string())?;
            if let (Ok(app), Some(before)) = (c.app(), before_bundle) {
                if let Ok(after) = app
                    .capture_graph_bundle(std::slice::from_ref(&nid), &[])
                    .await
                {
                    let _ = app
                        .record_audit_event(epistia::app::NewAuditEvent {
                            scope: "resolve".into(),
                            actor: "mcp".into(),
                            origin: "mcp".into(),
                            action: "update_node".into(),
                            summary: reason
                                .map(|r| format!("update_node {nid}: {r}"))
                                .unwrap_or_else(|| format!("update_node {nid}")),
                            target_ids: vec![nid.clone()],
                            meta_json: json!({ "node_id": nid }),
                            before,
                            after,
                            undoable: true,
                            linked_event_id: None,
                        })
                        .await;
                }
            }
            let updated_node = c.store().get_node(ns, &nid).await.map_err(|e| e.to_string())?;
            let final_label = new_label.unwrap_or_else(|| existing.label.clone());
            let final_body = new_body.unwrap_or_else(|| existing.body.clone());
            let final_kind = new_kind.unwrap_or_else(|| existing.kind.clone());
            let final_props = updated_node.and_then(|n| n.props);
            if p.source_text.is_some() || reason.is_some() {
                let payload = p.source_text.clone().unwrap_or_else(|| {
                    format!(
                        "Updated node '{}' ({}): {}{}",
                        final_label,
                        final_kind,
                        final_body,
                        reason.map(|r| format!(" [reason: {r}]")).unwrap_or_default()
                    )
                });
                let sid = c
                    .add_source(&p.source_uri, Some("text/plain"), &payload)
                    .await
                    .map_err(|e| e.to_string())?;
                let _ = c.add_mention(&nid, &sid, 0, payload.len() as i64).await;
            }
            Ok(json!({
                "namespace": ns,
                "action": "update_node",
                "node_id": nid,
                "old_label": existing.label,
                "old_body": existing.body,
                "old_kind": existing.kind,
                "label": final_label,
                "body": final_body,
                "kind": final_kind,
                "props": final_props,
                "reembedded": c.embedder().is_some() && text_changed,
                "reason": reason,
            }))
        }
        "update_edge" => {
            let eid = p
                .edge_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("update_edge requires edge_id")?;
            if p.props.is_some() && p.merge_props.is_some() {
                return Err("update_edge accepts either props or merge_props, not both".into());
            }
            if p.clear_props && (p.props.is_some() || p.merge_props.is_some()) {
                return Err("update_edge cannot combine clear_props with props or merge_props".into());
            }
            let props_patch = if p.clear_props {
                Some(epistia::PropsPatch::Replace(None))
            } else if let Some(mp) = p.merge_props {
                epistia::validate_props_object(&mp).map_err(|e| e.to_string())?;
                Some(epistia::PropsPatch::Merge(mp))
            } else if let Some(rp) = p.props {
                epistia::validate_props_object(&rp).map_err(|e| e.to_string())?;
                Some(epistia::PropsPatch::Replace(Some(rp)))
            } else {
                None
            };
            if props_patch.is_none() {
                return Err("update_edge requires one of props, merge_props, or clear_props".into());
            }
            let before_bundle = if let Ok(app) = c.app() {
                app.capture_graph_bundle(&[], &[eid.to_string()]).await.ok()
            } else {
                None
            };
            let ok = c
                .update_edge(
                    eid,
                    &epistia::EdgeUpdate {
                        props: props_patch,
                        ..Default::default()
                    },
                )
                .await
                .map_err(|e| e.to_string())?;
            if !ok {
                return Err(format!("edge {eid} not found in namespace {ns}"));
            }
            if let (Ok(app), Some(before)) = (c.app(), before_bundle) {
                if let Ok(after) = app.capture_graph_bundle(&[], &[eid.to_string()]).await {
                    let _ = app
                        .record_audit_event(epistia::app::NewAuditEvent {
                            scope: "resolve".into(),
                            actor: "mcp".into(),
                            origin: "mcp".into(),
                            action: "update_edge".into(),
                            summary: reason
                                .map(|r| format!("update_edge {eid}: {r}"))
                                .unwrap_or_else(|| format!("update_edge {eid}")),
                            target_ids: vec![eid.to_string()],
                            meta_json: json!({ "edge_id": eid }),
                            before,
                            after,
                            undoable: true,
                            linked_event_id: None,
                        })
                        .await;
                }
            }
            let updated = c
                .store()
                .get_edge(ns, eid)
                .await
                .map_err(|e| e.to_string())?;
            Ok(json!({
                "namespace": ns,
                "action": "update_edge",
                "edge_id": eid,
                "props": updated.and_then(|e| e.props),
                "reason": reason,
            }))
        }
        "alias_node" => {
            let aid = p
                .alias_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("alias_node requires alias_id")?;
            let cid = p
                .canonical_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("alias_node requires canonical_id")?;
            let target_ids = vec![aid.to_string(), cid.to_string()];
            let before_bundle = if let Ok(app) = c.app() {
                app.capture_graph_bundle(&target_ids, &[]).await.ok()
            } else {
                None
            };
            c.alias_node(aid, cid, None, None, None)
                .await
                .map_err(|e| e.to_string())?;
            if let (Ok(app), Some(before)) = (c.app(), before_bundle) {
                if let Ok(after) = app.capture_graph_bundle(&target_ids, &[]).await {
                    let _ = app
                        .record_audit_event(epistia::app::NewAuditEvent {
                            scope: "resolve".into(),
                            actor: "mcp".into(),
                            origin: "mcp".into(),
                            action: "alias_node".into(),
                            summary: reason
                                .map(|r| format!("alias_node {aid} -> {cid}: {r}"))
                                .unwrap_or_else(|| format!("alias_node {aid} -> {cid}")),
                            target_ids,
                            meta_json: json!({ "alias_id": aid, "canonical_id": cid }),
                            before,
                            after,
                            undoable: true,
                            linked_event_id: None,
                        })
                        .await;
                }
            }
            Ok(json!({
                "namespace": ns,
                "action": "alias_node",
                "alias_id": aid,
                "canonical_id": cid,
                "reason": reason,
            }))
        }
        "unalias_node" => {
            let aid = p
                .alias_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("unalias_node requires alias_id")?;
            let target_ids = vec![aid.to_string()];
            let before_bundle = if let Ok(app) = c.app() {
                app.capture_graph_bundle(&target_ids, &[]).await.ok()
            } else {
                None
            };
            let removed = c.unalias_node(aid).await.map_err(|e| e.to_string())?;
            if removed {
                if let (Ok(app), Some(before)) = (c.app(), before_bundle) {
                    if let Ok(after) = app.capture_graph_bundle(&target_ids, &[]).await {
                        let _ = app
                            .record_audit_event(epistia::app::NewAuditEvent {
                                scope: "resolve".into(),
                                actor: "mcp".into(),
                                origin: "mcp".into(),
                                action: "unalias_node".into(),
                                summary: reason
                                    .map(|r| format!("unalias_node {aid}: {r}"))
                                    .unwrap_or_else(|| format!("unalias_node {aid}")),
                                target_ids,
                                meta_json: json!({ "alias_id": aid }),
                                before,
                                after,
                                undoable: true,
                                linked_event_id: None,
                            })
                            .await;
                    }
                }
            }
            Ok(json!({
                "namespace": ns,
                "action": "unalias_node",
                "alias_id": aid,
                "removed": removed,
                "reason": reason,
            }))
        }
        other => Err(format!(
            "unknown action '{other}'; expected resolve_contradiction | supersede | confirm_edge | reject_edge | update_node | update_edge | alias_node | unalias_node"
        )),
    }
}

// ── Shared read helpers ──────────────────────────────────────────────────────

fn log_judge_telemetry(tool: &str, ns: &str, calls: &[JudgeCallStats], total_ms: u64) -> Value {
    let total_state_bytes: usize = calls.iter().map(|c| c.state_bytes).sum();
    let total_request_bytes: usize = calls.iter().map(|c| c.request_bytes).sum();
    let total_input_tokens: u64 = calls.iter().map(|c| c.input_tokens).sum();
    let any_retried = calls.iter().any(|c| c.retried);
    eprintln!(
        "epistia-mcp judge tool={tool} ns={ns} calls={} total_ms={total_ms} state_bytes={total_state_bytes} request_bytes={total_request_bytes} input_tokens={total_input_tokens} retried={any_retried}",
        calls.len()
    );
    json!({
        "duration_ms": total_ms,
        "judge_calls": calls.len(),
        "state_bytes": total_state_bytes,
        "request_bytes": total_request_bytes,
        "input_tokens": total_input_tokens,
        "retried": any_retried,
        "calls": calls,
    })
}

fn edge_note_from_str(evidence: Option<&str>) -> Option<String> {
    evidence
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .and_then(|v| v.get("note").and_then(Value::as_str).map(|s| s.trim().to_string()))
        .filter(|s| !s.is_empty())
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn gate_str(g: Gate) -> &'static str {
    match g {
        Gate::Accepted => "accepted",
        Gate::BelowMargin => "below_margin",
    }
}

async fn mentions_for_nodes(c: &Epistia, ids: &[String]) -> HashMap<String, Vec<Value>> {
    c.store()
        .mentions_for_nodes(ids)
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|(nid, ms)| {
            let list = ms
                .into_iter()
                .map(|m| {
                    json!({
                        "uri": m.uri,
                        "char_start": m.char_start,
                        "char_end": m.char_end,
                        "ingested_at": m.ingested_at,
                    })
                })
                .collect();
            (nid, list)
        })
        .collect()
}

async fn contradictions_for_edges(c: &Epistia, edge_ids: &[String]) -> Vec<Value> {
    c.store()
        .contradictions_for_edges(edge_ids)
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|ct| {
            let note_a = edge_note_from_str(ct.edge_a.evidence.as_deref());
            let note_b = edge_note_from_str(ct.edge_b.evidence.as_deref());
            let mut ea = json!({
                "id": ct.edge_a.id,
                "triple": format!("{} —[{}]→ {}", ct.edge_a.src_label, ct.edge_a.rel_label, ct.edge_a.dst_label),
                "rel_body": ct.edge_a.rel_body,
                "status": ct.edge_a.status,
                "created_at": ct.edge_a.created_at,
            });
            if let Some(n) = note_a {
                ea["note"] = json!(n);
            }
            let mut eb = json!({
                "id": ct.edge_b.id,
                "triple": format!("{} —[{}]→ {}", ct.edge_b.src_label, ct.edge_b.rel_label, ct.edge_b.dst_label),
                "rel_body": ct.edge_b.rel_body,
                "status": ct.edge_b.status,
                "created_at": ct.edge_b.created_at,
            });
            if let Some(n) = note_b {
                eb["note"] = json!(n);
            }
            json!({
                "id": ct.id,
                "judge_p": ct.judge_p,
                "resolved": ct.resolved,
                "recorded_at": ct.created_at,
                "edge_a": ea,
                "edge_b": eb,
            })
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
async fn bidirectional_context(
    c: &Epistia,
    ns: &str,
    seeds: &[String],
    hops: u8,
    include_proposed: bool,
    include_superseded: bool,
    as_of: Option<&str>,
    layers: Option<&[String]>,
    record_usage: bool,
) -> (Vec<Value>, Vec<Value>) {
    let normalized_as_of = as_of
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| epistia::normalize_timestamp(s).ok());
    let is_point_in_time = normalized_as_of.is_some();
    let mut statuses = vec![EdgeStatus::Confirmed];
    let min_tentative_p = if include_proposed {
        None
    } else {
        c.default_min_tentative_p()
    };
    if include_proposed {
        statuses.push(EdgeStatus::Tentative);
        statuses.push(EdgeStatus::Proposed);
    } else if min_tentative_p.is_some() {
        statuses.push(EdgeStatus::Tentative);
    }
    if include_superseded || is_point_in_time {
        statuses.push(EdgeStatus::Superseded);
    }
    let temporal_cutoff = if let Some(ts) = normalized_as_of {
        Some(ts)
    } else if !include_superseded {
        Some(epistia::now_utc_iso())
    } else {
        None
    };
    let layer_filter: Option<Vec<String>> = layers
        .map(|ls| ls.iter().map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect::<Vec<_>>())
        .filter(|v| !v.is_empty());
    let allowed_node_ids: Option<HashSet<String>> = if let Some(lf) = &layer_filter {
        let all_nodes = c.store().content_nodes_summary(ns).await.unwrap_or_default();
        Some(
            all_nodes
                .into_iter()
                .filter(|n| lf.iter().any(|l| l.eq_ignore_ascii_case(&n.layer)))
                .map(|n| n.id)
                .collect(),
        )
    } else {
        None
    };
    let all_edges: Vec<_> = c
        .store()
        .resolved_edges(ns, &statuses, temporal_cutoff.as_deref())
        .await
        .unwrap_or_default()
        .into_iter()
        .filter(|e| {
            if let Some(lf) = &layer_filter {
                if !lf.iter().any(|l| l.eq_ignore_ascii_case(&e.layer)) {
                    return false;
                }
            }
            if let Some(ok_nodes) = &allowed_node_ids {
                if !ok_nodes.contains(&e.src) || !ok_nodes.contains(&e.dst) {
                    return false;
                }
            }
            if (e.status != "proposed" && e.status != "tentative") || include_proposed {
                true
            } else if e.status == "tentative" {
                min_tentative_p.is_some_and(|tp| e.judge_p.is_some_and(|p| p + 1e-6 >= tp as f64))
            } else {
                false
            }
        })
        .collect();

    let mut depth: HashMap<String, u8> = HashMap::new();
    let mut q: VecDeque<(String, u8)> = VecDeque::new();
    for s in seeds {
        if depth.insert(s.clone(), 0).is_none() {
            q.push_back((s.clone(), 0));
        }
    }
    while let Some((cur, d)) = q.pop_front() {
        if d >= hops {
            continue;
        }
        for e in &all_edges {
            if e.src == cur && !depth.contains_key(&e.dst) {
                depth.insert(e.dst.clone(), d + 1);
                q.push_back((e.dst.clone(), d + 1));
            }
            if e.dst == cur && !depth.contains_key(&e.src) {
                depth.insert(e.src.clone(), d + 1);
                q.push_back((e.src.clone(), d + 1));
            }
        }
    }

    let kept: Vec<_> = all_edges
        .into_iter()
        .filter(|e| depth.contains_key(&e.src) && depth.contains_key(&e.dst))
        .collect();
    let edge_ids: Vec<String> = kept.iter().map(|e| e.id.clone()).collect();
    if record_usage {
        c.store()
            .record_edge_usage(&edge_ids, epistia::store::CH_EDGE_TRAVERSAL);
    }
    let edge_usage_map = c.store().edge_usage_stats(ns, &edge_ids).await;
    let source_count_map = c
        .store()
        .edge_source_counts(ns, &edge_ids)
        .await
        .unwrap_or_default();

    let mut out_edges = Vec::new();
    for e in kept {
        let usage = edge_usage_map.get(&e.id);
        let source_count = source_count_map.get(&e.id).copied().unwrap_or(0);
        let certainty = epistia::edge_certainty_band(&e.status, e.judge_p, c.min_tentative_p());
        let ev_val: Value = e
            .evidence
            .as_deref()
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or(Value::Null);
        let mut obj = json!({
            "id": e.id,
            "src": e.src,
            "src_label": e.src_label,
            "relation": e.rel_label,
            "rel_body": e.rel_body,
            "dst": e.dst,
            "dst_label": e.dst_label,
            "layer": e.layer,
            "status": e.status,
            "certainty": certainty,
            "judge_p": e.judge_p,
            "source_count": source_count,
            "created_at": e.created_at,
            "age_days": usage.map(|u| round2(u.age_days)),
            "usage": usage.map(|u| json!({
                "use_count": u.use_count,
                "traversal_visits": u.traversal_visits,
                "judge_inclusions": u.judge_inclusions,
                "last_used_at": u.last_used_at,
            })),
        });
        if let Some(vf) = e.valid_from {
            obj["valid_from"] = json!(vf);
        }
        if let Some(vu) = e.valid_until {
            obj["valid_until"] = json!(vu);
        }
        if !ev_val.is_null() {
            if let Some(note) = ev_val.get("note").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
                obj["note"] = json!(note);
            }
            obj["evidence"] = ev_val;
        }
        out_edges.push(obj);
    }
    let mut contradictions = contradictions_for_edges(c, &edge_ids).await;
    if !include_superseded {
        contradictions.retain(|ct| !ct["resolved"].as_bool().unwrap_or(false));
    }
    (out_edges, contradictions)
}
