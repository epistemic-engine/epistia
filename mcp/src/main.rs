//! Standalone Epistia MCP stdio server binary.
//!
//! ```text
//! epistia-mcp [<db>] [--db-dir DIR] [--db NAME=PATH]... [--default NAME] [--namespace NS]
//! ```
//!
//! Providers and defaults are discovered automatically from each db's sidecar
//! (`<db>.yaml`, D46), `./epistia.yaml`, or `EPISTIA_*` env vars. When `--db-dir`
//! is set, new project databases created via `epistia_workspace` inherit
//! `<db-dir>/default.yaml` automatically. All diagnostics go to `stderr`;
//! `stdout` carries newline-delimited JSON-RPC 2.0 frames only.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use epistia_mcp::McpState;

fn usage() -> ! {
    eprintln!(
        "Epistia MCP — operational memory, multi-project workspace, Streamable HTTP & embedded viewer\n\n\
         usage:\n\
         \x20 epistia-mcp [<db>] [--db-dir DIR] [--db NAME=PATH]... [--default NAME] [--namespace NS]\n\
         \x20             [--http HOST:PORT] [--token TOKEN]\n\
         \x20 epistia-mcp init-hooks [--target claude|cursor|antigravity] [--db-dir DIR]\n\n\
         \x20 <db>             Initial SQLite database path (or EPISTIA_SQLITE / epistia.yaml)\n\
         \x20 --db-dir DIR     Managed directory of per-project <name>.db files (or EPISTIA_DB_DIR)\n\
         \x20 --db NAME=PATH   Register an extra named database alias (repeatable)\n\
         \x20 --default NAME   Initial database name from --db-dir or --db aliases\n\
         \x20 --namespace NS   Override initial active namespace\n\
         \x20 --http ADDR      Serve Streamable HTTP MCP 2025-03-26 at http://ADDR/mcp instead of stdio\n\
         \x20 --token TOKEN    Bearer auth token for --http (mandatory on non-localhost bind; env: EPISTIA_MCP_TOKEN)\n\n\
         providers: <db>.yaml sidecar (D46) / <db-dir>/default.yaml / epistia.yaml / EPISTIA_* env"
    );
    std::process::exit(2);
}

fn stem_name(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("default")
        .to_string()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();

    // Subcommand: `epistia-mcp init-hooks [--target claude|cursor|antigravity] [--db-dir DIR]`
    if args.first().map(String::as_str) == Some("init-hooks") {
        let mut target = "claude".to_string();
        let mut db_dir_arg: Option<String> = None;
        let mut j = 1usize;
        while j < args.len() {
            match args[j].as_str() {
                "--target" | "-t" => {
                    j += 1;
                    target = args.get(j).cloned().unwrap_or_else(|| usage());
                }
                "--db-dir" => {
                    j += 1;
                    db_dir_arg = Some(args.get(j).cloned().unwrap_or_else(|| usage()));
                }
                "--help" | "-h" => usage(),
                _ => usage(),
            }
            j += 1;
        }
        print!("{}", epistia_mcp::render_init_hooks(&target, db_dir_arg.as_deref()));
        return Ok(());
    }

    let mut positional_db: Option<PathBuf> = None;
    let mut db_dir: Option<PathBuf> = std::env::var("EPISTIA_DB_DIR").ok().map(PathBuf::from);
    let mut aliases: HashMap<String, PathBuf> = HashMap::new();
    let mut default_name: Option<String> = None;
    let mut namespace: Option<String> = None;
    let mut http_bind: Option<String> = None;
    let mut http_token: Option<String> = std::env::var("EPISTIA_MCP_TOKEN")
        .ok()
        .filter(|s| !s.trim().is_empty());

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--db-dir" => {
                i += 1;
                db_dir = Some(PathBuf::from(args.get(i).cloned().unwrap_or_else(|| usage())));
            }
            "--db" => {
                i += 1;
                let spec = args.get(i).cloned().unwrap_or_else(|| usage());
                let Some((name, path)) = spec.split_once('=') else {
                    eprintln!("epistia-mcp: --db expects NAME=PATH, got '{spec}'");
                    usage();
                };
                if !McpState::is_valid_db_name(name) {
                    eprintln!("epistia-mcp: invalid --db alias name '{name}'");
                    usage();
                }
                aliases.insert(name.to_string(), PathBuf::from(path));
            }
            "--default" => {
                i += 1;
                default_name = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--namespace" | "-n" => {
                i += 1;
                namespace = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--http" => {
                i += 1;
                http_bind = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--token" => {
                i += 1;
                http_token = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--help" | "-h" => usage(),
            a if a.starts_with('-') => {
                eprintln!("epistia-mcp: unknown flag: {a}");
                usage();
            }
            a => {
                if positional_db.is_some() {
                    eprintln!("epistia-mcp: unexpected extra argument: {a}");
                    usage();
                }
                positional_db = Some(PathBuf::from(a));
            }
        }
        i += 1;
    }

    // Resolve the initial database name + path.
    let (initial_name, initial_path): (String, Option<PathBuf>) = if let Some(p) = positional_db {
        (stem_name(&p), Some(p))
    } else if let Some(name) = default_name {
        if let Some(p) = aliases.get(&name) {
            (name, Some(p.clone()))
        } else if let Some(dir) = &db_dir {
            (name.clone(), Some(dir.join(format!("{name}.db"))))
        } else {
            eprintln!("epistia-mcp: --default '{name}' not found in --db aliases and no --db-dir set");
            usage();
        }
    } else if let Some(dir) = &db_dir {
        let candidate = dir.join("memory.db");
        if candidate.exists() {
            ("memory".to_string(), Some(candidate))
        } else if let Some((k, p)) = aliases.iter().next() {
            (k.clone(), Some(p.clone()))
        } else {
            ("memory".to_string(), Some(candidate))
        }
    } else if let Some((k, p)) = aliases.iter().next() {
        (k.clone(), Some(p.clone()))
    } else {
        ("default".to_string(), None)
    };

    if let Some(dir) = &db_dir {
        let _ = std::fs::create_dir_all(dir);
    }

    let mut builder = epistia::Epistia::builder();
    if let Some(ref path) = initial_path {
        builder = builder.sqlite(path);
    }
    if let Some(ref ns) = namespace {
        builder = builder.namespace(ns);
    }

    let epistia = builder.build().await?;
    eprintln!(
        "epistia-mcp {} ready (db={}, namespace={}, embedder={}, judge={}, db_dir={}, aliases={})",
        env!("CARGO_PKG_VERSION"),
        initial_name,
        epistia.namespace(),
        epistia.embedder().map(|e| e.model()).unwrap_or("none"),
        epistia.judge_provider().map(|j| j.model()).unwrap_or("none"),
        db_dir
            .as_ref()
            .map(|d| d.display().to_string())
            .unwrap_or_else(|| "none".into()),
        aliases.len(),
    );

    let state = match initial_path {
        Some(path) => McpState::with_registry(db_dir, aliases, initial_name, path, epistia),
        None => McpState::from_epistia(initial_name, None, epistia),
    };

    if let Some(bind) = http_bind {
        epistia_mcp::serve_http(std::sync::Arc::new(state), &bind, http_token)
            .await
            .map_err(std::io::Error::other)?;
    } else {
        epistia_mcp::serve_stdio(&state).await?;
    }
    Ok(())
}
