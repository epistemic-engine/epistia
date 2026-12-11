//! Integration tests for modern AI-harness MCP capabilities (Tiers 1–3):
//! - Tool annotations (`readOnlyHint`, `destructiveHint`, `idempotentHint`) & global `db`/`namespace`/`compact`
//! - Stateless per-call `db` / `namespace` routing (multi-agent safe, never mutates active workspace)
//! - `epistia_briefing` (0-LLM <50ms session bootstrap + `cwd` auto-resolution)
//! - MCP Prompts (`prompts/list` + `prompts/get`)
//! - `epistia_state` (isolated handoffs, docs, audit, Undo/Redo, Trash)
//! - `epistia_ingest` (structured CSV ingest + live MCP `notifications/progress` over stdio)
//! - Streamable HTTP transport (`POST /mcp` JSON & SSE progress + Bearer token auth + `GET /health`)
//! - `render_init_hooks` lifecycle templates

use std::collections::HashMap;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use epistia::{Epistia, Node};
use epistia_mcp::{
    call_tool, handle_request, http_router, render_init_hooks, serve_streams, tool_definitions,
    McpState,
};
use serde_json::{json, Value};
use tower::ServiceExt;

#[test]
fn all_13_tools_expose_mcp_annotations_and_global_db_ns_compact_params() {
    let tools = tool_definitions();
    let arr = tools.as_array().unwrap();
    assert_eq!(arr.len(), 13);

    for t in arr {
        let name = t["name"].as_str().unwrap();
        let ann = t["annotations"]
            .as_object()
            .unwrap_or_else(|| panic!("missing annotations on {name}"));
        assert!(ann.contains_key("readOnlyHint"), "missing readOnlyHint on {name}");
        assert!(ann.contains_key("destructiveHint"), "missing destructiveHint on {name}");
        assert!(ann.contains_key("idempotentHint"), "missing idempotentHint on {name}");

        let props = t["inputSchema"]["properties"].as_object().unwrap();
        assert!(props.contains_key("db"), "missing per-call `db` param on {name}");
        assert!(props.contains_key("namespace"), "missing per-call `namespace` param on {name}");
        assert!(props.contains_key("compact"), "missing `compact` param on {name}");
    }

    let briefing = arr.iter().find(|t| t["name"] == "epistia_briefing").unwrap();
    assert_eq!(briefing["annotations"]["readOnlyHint"], true);
    let resolve = arr.iter().find(|t| t["name"] == "epistia_resolve").unwrap();
    assert_eq!(resolve["annotations"]["destructiveHint"], true);
}

#[tokio::test]
async fn stateless_per_call_db_routing_cwd_resolve_briefing_and_compact_mode() {
    let tmp = std::env::temp_dir().join(format!("epistia_mcp_harness_{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&tmp).unwrap();
    let alpha_path = tmp.join("alpha.db");
    let beta_path = tmp.join("beta.db");

    let c_alpha = Epistia::builder()
        .sqlite(&alpha_path)
        .namespace("default")
        .build()
        .await
        .unwrap();
    c_alpha
        .add_node(Node::new("topic", "Alpha Service", "Primary billing API on port 8081."))
        .await
        .unwrap();

    let c_beta = Epistia::builder()
        .sqlite(&beta_path)
        .namespace("default")
        .build()
        .await
        .unwrap();
    let beta_deferred = c_beta
        .add_node(
            Node::new("article", "Beta Spec Section 9", "Deferred caching rules for Beta worker.")
                .props(json!({
                    "materialization_state": "deferred",
                    "triage_tier": "deferred",
                    "triage_reason": "Borderline caching details"
                })),
        )
        .await
        .unwrap();
    drop(c_beta);

    let state = McpState::with_registry(
        Some(tmp.clone()),
        HashMap::new(),
        "alpha".into(),
        alpha_path,
        c_alpha,
    );

    // 1. Stateless per-call recall targeting `db: "beta"` WITHOUT switching global active DB!
    let rec_beta = call_tool(
        &state,
        "epistia_recall",
        json!({ "query": "Beta worker caching", "mode": "text", "db": "beta", "compact": true }),
    )
    .await
    .unwrap();
    assert_eq!(rec_beta["hits"][0]["id"], beta_deferred);

    // Active DB MUST still be `alpha`!
    let ws = call_tool(&state, "epistia_workspace", json!({ "action": "status" }))
        .await
        .unwrap();
    assert_eq!(ws["active_db"], "alpha");

    // 2. Save isolated session handoff in `beta` via stateless `epistia_state(db="beta")`
    let saved = call_tool(
        &state,
        "epistia_state",
        json!({
            "action": "save_handoff",
            "db": "beta",
            "summary": "Finished caching prototype; retry jitter still pending.",
            "next_steps": ["Add backoff tests", "Benchmark Redis pool"]
        }),
    )
    .await
    .unwrap();
    assert_eq!(saved["saved"], true);
    assert_eq!(saved["db"], "beta");

    // Verify handoff does NOT pollute beta graph recall
    let rec_handoff = call_tool(
        &state,
        "epistia_recall",
        json!({ "query": "retry jitter prototype", "mode": "text", "db": "beta" }),
    )
    .await
    .unwrap();
    assert!(rec_handoff["hits"].as_array().unwrap().is_empty());

    // 3. `epistia_workspace(action="resolve", cwd=...)` matches `beta` from directory name
    let fake_repo = tmp.join("beta");
    std::fs::create_dir_all(&fake_repo).unwrap();
    let resolved = call_tool(
        &state,
        "epistia_workspace",
        json!({ "action": "resolve", "cwd": fake_repo.display().to_string() }),
    )
    .await
    .unwrap();
    assert_eq!(resolved["matched_db"], "beta");
    assert_eq!(resolved["exists"], true);

    // 4. `epistia_briefing` auto-resolves `beta` via `cwd`, returns relevant knowledge,
    //    deferred candidate, AND latest handoff in one <50ms 0-LLM call!
    let brief = call_tool(
        &state,
        "epistia_briefing",
        json!({
            "task": "Beta worker caching",
            "cwd": fake_repo.display().to_string(),
            "compact": true
        }),
    )
    .await
    .unwrap();
    assert_eq!(brief["db"], "beta");
    assert_eq!(brief["deferred_candidates"][0]["node_id"], beta_deferred);
    assert!(brief["latest_handoff"]["summary"]
        .as_str()
        .unwrap()
        .contains("caching prototype"));

    // Active DB is STILL `alpha`!
    let ws2 = call_tool(&state, "epistia_workspace", json!({ "action": "status" }))
        .await
        .unwrap();
    assert_eq!(ws2["active_db"], "alpha");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn mcp_prompts_state_trash_restore_and_stdio_progress_notifications() {
    let c = Epistia::builder().sqlite(":memory:").namespace("t").build().await.unwrap();
    let nid = c
        .add_node(Node::new("topic", "Temp Node", "Soft-deletable node").slug("temp-node"))
        .await
        .unwrap();
    c.soft_delete_node(&nid).await.unwrap();
    let state = McpState::from_epistia("mem", None, c);

    // 1. prompts/get works for all 4 built-in prompts
    for (pname, args) in [
        ("briefing", json!({ "task": "auth refactor" })),
        ("record_adr", json!({ "title": "Use SQLite", "decision": "SQLite default", "rationale": "Zero infra" })),
        ("preflight_refactor", json!({ "proposal": "Switch JSON serializer" })),
        ("session_handoff", json!({ "summary": "Completed MCP Tier 1-3" })),
    ] {
        let resp = handle_request(
            &state,
            json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "prompts/get",
                "params": { "name": pname, "arguments": args }
            }),
        )
        .await
        .unwrap();
        assert!(
            resp["result"]["messages"][0]["content"]["text"]
                .as_str()
                .map(|s| !s.is_empty())
                .unwrap_or(false),
            "prompt {pname} returned empty message"
        );
    }

    // 2. epistia_state trash_list & trash_restore
    let trash = call_tool(&state, "epistia_state", json!({ "action": "trash_list" }))
        .await
        .unwrap();
    assert_eq!(trash["deleted_nodes"].as_array().unwrap().len(), 1);
    let restored = call_tool(
        &state,
        "epistia_state",
        json!({ "action": "trash_restore", "node_id": nid }),
    )
    .await
    .unwrap();
    assert_eq!(restored["outcome"]["restored"], true);

    // 3. epistia_ingest (structured CSV, 0 LLM calls) over stdio with `_meta.progressToken`
    //    emits live `notifications/progress` frames before the final JSON-RPC response!
    let csv = "Region;Year;Rate\nNorth;2025;88,5\nNorth;2026*;90,1\nSouth;2025;79,0\nSouth;2026*;81,2\n";
    let req = json!({
        "jsonrpc": "2.0",
        "id": 42,
        "method": "tools/call",
        "params": {
            "name": "epistia_ingest",
            "arguments": {
                "content": csv,
                "filename": "rates.csv",
                "title": "Regional Rates",
                "compact": true
            },
            "_meta": { "progressToken": "tok-csv-1" }
        }
    });
    let input = format!("{}\n", req);
    let mut output: Vec<u8> = Vec::new();
    serve_streams(&state, input.as_bytes(), &mut output).await.unwrap();
    let lines: Vec<Value> = String::from_utf8(output)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    assert!(
        lines.iter().any(|m| m["method"] == "notifications/progress"
            && m["params"]["progressToken"] == "tok-csv-1"),
        "expected notifications/progress frames over stdio, got: {lines:?}"
    );
    let final_resp = lines.last().unwrap();
    assert_eq!(final_resp["id"], 42);
    assert_eq!(final_resp["result"]["isError"], false);
    assert_eq!(final_resp["result"]["structuredContent"]["kind"], "structured");
    assert_eq!(final_resp["result"]["structuredContent"]["report"]["row_count"], 4);
}

#[tokio::test]
async fn streamable_http_mcp_supports_auth_json_sse_progress_and_health() {
    let c = Epistia::builder().sqlite(":memory:").namespace("t").build().await.unwrap();
    let state = Arc::new(McpState::from_epistia("mem", None, c));
    let app = http_router(state, Some("secret-tok".into()));

    // 1. /health works
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 2. /mcp rejects missing token with 401
    let resp_unauth = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"jsonrpc":"2.0","id":1,"method":"ping"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_unauth.status(), StatusCode::UNAUTHORIZED);

    // 3. /mcp with Bearer token + Accept: text/event-stream streams SSE progress + final response
    let csv = "ColA;ColB\nx;1\ny;2\n";
    let body = json!({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {
            "name": "epistia_ingest",
            "arguments": { "content": csv, "filename": "mini.csv" },
            "_meta": { "progressToken": "sse-7" }
        }
    });
    let resp_sse = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp")
                .header("content-type", "application/json")
                .header("accept", "text/event-stream")
                .header("authorization", "Bearer secret-tok")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_sse.status(), StatusCode::OK);
    let sse_text = String::from_utf8(
        axum::body::to_bytes(resp_sse.into_body(), 1 << 20)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(sse_text.contains("notifications/progress"));
    assert!(sse_text.contains("\"progressToken\":\"sse-7\""));
    assert!(sse_text.contains("\"id\":7"));

    // 4. Lifecycle hook templates render cleanly
    assert!(render_init_hooks("claude", Some("~/.epistia")).contains("SessionStart"));
    assert!(render_init_hooks("cursor", Some("~/.epistia")).contains(".cursor/mcp.json"));
    assert!(render_init_hooks("antigravity", Some("~/.epistia")).contains("--http"));
}
