//! Epistia MCP server (`epistia-mcp`) — operational AI memory, neuro-symbolic reasoning,
//! isolated session state, and direct ingestion over stdio & Streamable HTTP (MCP 2025-03-26).
//!
//! Exposes 13 annotated tools (with stateless per-call `db` / `namespace` routing and optional
//! `compact: true` output), 4 first-class MCP Prompts (`briefing`, `record_adr`,
//! `preflight_refactor`, `session_handoff`), live `notifications/progress`, and 5 self-documenting
//! MCP Resources (`epistia://guide/*` + `epistia://workspace/current`).

pub mod guide;
pub mod harness;
pub mod http;
pub mod progress;
pub mod prompts;
pub mod protocol;
pub mod state;
pub mod tools;

pub use guide::{read_resource, resource_definitions, SERVER_INSTRUCTIONS};
pub use harness::render_init_hooks;
pub use http::{router as http_router, serve_http};
pub use progress::ProgressSink;
pub use prompts::{get_prompt, prompt_definitions};
pub use protocol::{handle_request, handle_request_with_progress, serve_stdio, serve_streams};
pub use state::McpState;
pub use tools::{call_tool, call_tool_with_progress, tool_definitions};
