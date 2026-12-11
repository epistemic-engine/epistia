//! First-class MCP Prompts (`prompts/list` + `prompts/get`) for coding and research harnesses.
//!
//! Gives Claude Code, Cursor, Antigravity, and other MCP clients instant reusable slash-workflows
//! backed by Epistia's epistemic memory, conflict detection, and isolated session handoffs.

use serde_json::{json, Value};

/// Metadata returned for `prompts/list`.
pub fn prompt_definitions() -> Value {
    json!([
        {
            "name": "briefing",
            "description": "Zero-LLM (<50 ms) session bootstrap: loads relevant architectural decisions, known traps, open contradictions, deferred sources, and the latest session handoff for the current task.",
            "arguments": [
                {
                    "name": "task",
                    "description": "Current task, bug, or feature being worked on",
                    "required": false
                },
                {
                    "name": "cwd",
                    "description": "Working directory / repository path for automatic project DB matching",
                    "required": false
                },
                {
                    "name": "db",
                    "description": "Optional explicit Epistia database name override",
                    "required": false
                }
            ]
        },
        {
            "name": "record_adr",
            "description": "Record a durable Architecture Decision Record (ADR) with provenance, checking existing decisions for contradictions or supersession first.",
            "arguments": [
                {
                    "name": "title",
                    "description": "Short decision title (e.g. 'Use PostgreSQL + pgvector for multi-user mode')",
                    "required": true
                },
                {
                    "name": "decision",
                    "description": "What was decided",
                    "required": true
                },
                {
                    "name": "rationale",
                    "description": "Why this option was chosen over alternatives",
                    "required": true
                },
                {
                    "name": "db",
                    "description": "Optional target Epistia database name",
                    "required": false
                }
            ]
        },
        {
            "name": "preflight_refactor",
            "description": "Check a proposed refactor or architectural change against existing decisions, infrastructure limits, and known traps before editing code.",
            "arguments": [
                {
                    "name": "proposal",
                    "description": "Summary of the proposed change or refactor",
                    "required": true
                },
                {
                    "name": "db",
                    "description": "Optional Epistia database name",
                    "required": false
                }
            ]
        },
        {
            "name": "session_handoff",
            "description": "Save a clean isolated session handoff in epistia::app (zero graph pollution) and persist any newly discovered durable decisions or traps before ending or compacting a session.",
            "arguments": [
                {
                    "name": "summary",
                    "description": "Brief summary of what was accomplished in this session",
                    "required": true
                },
                {
                    "name": "next_steps",
                    "description": "Pending tasks or open questions for the next session/agent",
                    "required": false
                },
                {
                    "name": "db",
                    "description": "Optional Epistia database name",
                    "required": false
                }
            ]
        }
    ])
}

/// Resolve a `prompts/get` request into MCP prompt messages.
pub fn get_prompt(name: &str, args: &Value) -> Result<Value, String> {
    let arg_str = |k: &str| -> String {
        args.get(k)
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("")
            .to_string()
    };

    let db_clause = {
        let db = arg_str("db");
        if db.is_empty() {
            String::new()
        } else {
            format!(" targeting `db: \"{db}\"`")
        }
    };

    match name {
        "briefing" => {
            let task = arg_str("task");
            let cwd = arg_str("cwd");
            let mut prompt = format!(
                "Call `epistia_briefing`{db_clause} with `compact: true`"
            );
            if !task.is_empty() {
                prompt.push_str(&format!(", `task: \"{task}\"`"));
            }
            if !cwd.is_empty() {
                prompt.push_str(&format!(", `cwd: \"{cwd}\"`"));
            }
            prompt.push_str(
                ". Then give me a concise 5-bullet briefing covering: (1) relevant prior architectural decisions and traps, (2) any open contradictions requiring attention, (3) any matching deferred sources we may want to materialize on demand, and (4) the latest session handoff if present."
            );
            Ok(json!({
                "description": "Session context bootstrap via epistia_briefing",
                "messages": [{
                    "role": "user",
                    "content": { "type": "text", "text": prompt }
                }]
            }))
        }
        "record_adr" => {
            let title = arg_str("title");
            let decision = arg_str("decision");
            let rationale = arg_str("rationale");
            if title.is_empty() || decision.is_empty() {
                return Err("prompt 'record_adr' requires `title` and `decision`".into());
            }
            let prompt = format!(
                "Record an Architecture Decision Record{db_clause}:\n\
                 - Title: {title}\n\
                 - Decision: {decision}\n\
                 - Rationale: {rationale}\n\n\
                 Steps:\n\
                 1. Run `epistia_recall`{db_clause} for existing decisions related to '{title}'.\n\
                 2. If an older decision is explicitly replaced, call `epistia_resolve(action=\"supersede\")` with a clear reason; if an unexpected contradiction exists, report it before overwriting.\n\
                 3. Persist the new ADR via structured `epistia_remember(nodes, edges, source_uri=\"mcp://adr/...\", source_text=..., verify=true)` putting status/date metadata in `node.props`.\n\
                 4. Confirm what was saved and any contradiction/verification outcome."
            );
            Ok(json!({
                "description": "Record and verify an Architecture Decision Record",
                "messages": [{
                    "role": "user",
                    "content": { "type": "text", "text": prompt }
                }]
            }))
        }
        "preflight_refactor" => {
            let proposal = arg_str("proposal");
            if proposal.is_empty() {
                return Err("prompt 'preflight_refactor' requires `proposal`".into());
            }
            let prompt = format!(
                "Before implementing this change, run an epistemic preflight check{db_clause} for:\n\
                 \"{proposal}\"\n\n\
                 Steps:\n\
                 1. Call `epistia_briefing(task=\"{proposal}\", compact=true)`{db_clause} to inspect related prior decisions, traps, and open contradictions.\n\
                 2. If a calibrated Judge is available, verify key assumptions with `epistia_ask` (`evidence_pack` or `atomic_claim`, `include_source_spans: true`).\n\
                 3. Report clearly: (a) aligned constraints, (b) any conflicting prior decisions (with source provenance), (c) uncertain / unproven assumptions (`open_world_unproven`), and (d) whether it is safe to proceed."
            );
            Ok(json!({
                "description": "Conflict-aware preflight check before refactoring",
                "messages": [{
                    "role": "user",
                    "content": { "type": "text", "text": prompt }
                }]
            }))
        }
        "session_handoff" => {
            let summary = arg_str("summary");
            let next_steps = arg_str("next_steps");
            if summary.is_empty() {
                return Err("prompt 'session_handoff' requires `summary`".into());
            }
            let prompt = format!(
                "Prepare a clean session handoff{db_clause}:\n\
                 - Summary: {summary}\n\
                 - Next steps: {next_steps}\n\n\
                 Steps:\n\
                 1. Save the session handoff in isolated app state (zero graph pollution) via `epistia_state(action=\"save_handoff\", key=\"latest\", summary=..., next_steps=...)`.\n\
                 2. If any durable architecture decisions, traps, or environment changes emerged that aren't in the knowledge graph yet, persist them via structured `epistia_remember(..., verify=true)`.\n\
                 3. Confirm the handoff is saved and ready for the next session."
            );
            Ok(json!({
                "description": "Persist an isolated session handoff and durable lessons",
                "messages": [{
                    "role": "user",
                    "content": { "type": "text", "text": prompt }
                }]
            }))
        }
        other => Err(format!(
            "unknown prompt '{other}'; available: briefing, record_adr, preflight_refactor, session_handoff"
        )),
    }
}
