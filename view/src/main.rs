//! Standalone Epistia View binary (VD7/VD8).
//!
//! ```text
//! epistia-view <db> [--bind ADDR] [--port N] [--token TOKEN] [--allow-debug]
//! ```
//!
//! Providers come from the db sidecar (`<db>.yaml`, D46), epistia.yaml in the
//! working directory, or EPISTIA_* env — the core builder resolves them.
//! Non-localhost binds REQUIRE a token (VD8); debug actions arrive in V3.

use std::sync::Arc;

fn usage() -> ! {
    eprintln!(
        "Epistia Studio — visual inspector & ingest studio for Epistia graphs\n\n\
         usage: epistia-view [<db> | --demo] [--db-dir DIR] [--bind ADDR] [--port N] [--token TOKEN] [--allow-debug]\n\n\
         \x20 --demo        seed & launch a rich temporary demo graph with --allow-debug enabled\n\
         \x20 --db-dir DIR  directory containing `.db` graphs for multi-DB switching & creating new graphs\n\
         \x20 --bind ADDR   bind address (default 127.0.0.1; non-localhost requires a token)\n\
         \x20 --port N      port (default 8090)\n\
         \x20 --token T     bearer token (or EPISTIA_VIEW_TOKEN env)\n\
         \x20 --allow-debug enable write actions (Review, Ingest Studio, Settings, Undo/Redo, Restore)\n\n\
         providers: <db>.yaml sidecar (D46) / default.yaml / epistia.yaml / EPISTIA_* env"
    );
    std::process::exit(2);
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut db: Option<String> = None;
    let mut db_dir: Option<std::path::PathBuf> = None;
    let mut bind = "127.0.0.1".to_string();
    let mut port: u16 = 8090;
    let mut token = std::env::var("EPISTIA_VIEW_TOKEN").ok();
    let mut allow_debug = false;
    let mut demo_mode = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--demo" => {
                demo_mode = true;
                allow_debug = true;
            }
            "--db-dir" => {
                i += 1;
                db_dir = Some(std::path::PathBuf::from(args.get(i).cloned().unwrap_or_else(|| usage())));
            }
            "--bind" => {
                i += 1;
                bind = args.get(i).cloned().unwrap_or_else(|| usage());
            }
            "--port" => {
                i += 1;
                port = args.get(i).and_then(|p| p.parse().ok()).unwrap_or_else(|| usage());
            }
            "--token" => {
                i += 1;
                token = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--allow-debug" => {
                allow_debug = true;
            }
            "--help" | "-h" => usage(),
            a if a.starts_with('-') => {
                eprintln!("unknown flag: {a}");
                usage();
            }
            a => {
                if db.is_some() {
                    usage();
                }
                db = Some(a.to_string());
            }
        }
        i += 1;
    }

    let db = if demo_mode {
        let demo_path = std::env::temp_dir().join("epistia-studio-demo.db");
        epistia_view::demo::seed_demo_db(&demo_path).await?;
        demo_path.to_string_lossy().to_string()
    } else {
        match (db, &db_dir) {
            (Some(path), _) => path,
            (None, Some(dir)) => {
                std::fs::create_dir_all(dir)?;
                let mut found: Vec<std::path::PathBuf> = std::fs::read_dir(dir)?
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_file()
                            && p.extension().and_then(|s| s.to_str()) == Some("db")
                            && !p
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("")
                                .ends_with(".manage.db")
                    })
                    .collect();
                found.sort();
                found
                    .into_iter()
                    .next()
                    .unwrap_or_else(|| dir.join("default.db"))
                    .to_string_lossy()
                    .to_string()
            }
            (None, None) => usage(),
        }
    };

    // VD8: headless-first security — remote binds must authenticate.
    let local = matches!(bind.as_str(), "127.0.0.1" | "localhost" | "::1");
    if !local && token.is_none() {
        eprintln!("refusing to bind {bind} without a token (VD8): pass --token or set EPISTIA_VIEW_TOKEN");
        std::process::exit(1);
    }

    // The core builder discovers the db sidecar automatically (D46).
    let epistia = epistia::Epistia::builder().sqlite(&db).build().await?;
    let namespaces = epistia_view::service::namespaces(&epistia).await;
    let core_path = std::path::PathBuf::from(&db);
    let app = epistia_view::router(
        Arc::new(epistia),
        epistia_view::Options {
            token: token.clone(),
            allow_debug,
            core_path: Some(core_path),
            db_dir: db_dir.clone(),
        },
    );

    let listener = tokio::net::TcpListener::bind(format!("{bind}:{port}")).await?;
    println!("Epistia View — {db}");
    println!("  namespaces: {}", if namespaces.is_empty() { "(empty graph)".into() } else { namespaces.join(", ") });
    println!("  http://{bind}:{port}");
    if token.is_some() {
        println!("  token required: open http://{bind}:{port}/?token=… or send Authorization: Bearer");
    }
    println!("  {} · Ctrl-C to stop", if allow_debug { "DEBUG mode (VD3): review/entail/recanonicalize/unmerge enabled" } else { "read-only" });
    axum::serve(listener, app).await?;
    Ok(())
}
