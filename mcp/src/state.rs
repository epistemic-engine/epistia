//! Multi-database workspace state and in-process Epistia View server for `epistia-mcp`.
//!
//! Supports:
//! - A safe project database directory (`--db-dir <dir>`): each project/domain
//!   lives in `<dir>/<name>.db` with its own `<dir>/<name>.db.yaml` sidecar.
//!   New DBs created via `epistia_workspace(action="switch", create=true)` inherit
//!   `<dir>/default.yaml` (if present) and cached `judge_caps` automatically.
//! - Explicit named aliases (`--db name=/path/to/file.db`) for external graphs
//!   like `/tmp/epistia-bench/arxiv.db`.
//! - An optional in-process `epistia-view` HTTP server bound strictly to
//!   `127.0.0.1` (VD8), started/restarted/stopped on demand via `epistia_open_view`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use epistia::Epistia;
use serde_json::{json, Value};
use tokio::sync::{oneshot, Mutex, RwLock};
use tokio::task::JoinHandle;

struct ActiveDb {
    name: String,
    path: Option<PathBuf>,
    epistia: Arc<Epistia>,
}

struct ViewServer {
    port: u16,
    db_name: String,
    allow_debug: bool,
    shutdown: Option<oneshot::Sender<()>>,
    handle: JoinHandle<()>,
}

impl Drop for ViewServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        self.handle.abort();
    }
}

pub struct McpState {
    db_dir: Option<PathBuf>,
    aliases: HashMap<String, PathBuf>,
    active: RwLock<ActiveDb>,
    /// Stateless per-call database pool so concurrent agents/subagents can pass
    /// `db: "..."` / `namespace: "..."` without mutating global `active` state.
    pool: RwLock<HashMap<String, (PathBuf, Arc<Epistia>)>>,
    view: Mutex<Option<ViewServer>>,
}

impl McpState {
    /// Wrap a single `Epistia` instance (convenient for tests and single-db mode).
    pub fn from_epistia(name: impl Into<String>, path: Option<PathBuf>, epistia: Epistia) -> Self {
        let name = name.into();
        let mut aliases = HashMap::new();
        let db_dir = path
            .as_ref()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .filter(|d| !d.as_os_str().is_empty());
        if let Some(p) = &path {
            aliases.insert(name.clone(), p.clone());
        }
        Self {
            db_dir,
            aliases,
            active: RwLock::new(ActiveDb { name, path, epistia: Arc::new(epistia) }),
            pool: RwLock::new(HashMap::new()),
            view: Mutex::new(None),
        }
    }

    /// Build a multi-DB state with a managed `--db-dir` and optional named aliases.
    pub fn with_registry(
        db_dir: Option<PathBuf>,
        mut aliases: HashMap<String, PathBuf>,
        initial_name: String,
        initial_path: PathBuf,
        epistia: Epistia,
    ) -> Self {
        aliases.entry(initial_name.clone()).or_insert_with(|| initial_path.clone());
        Self {
            db_dir,
            aliases,
            active: RwLock::new(ActiveDb {
                name: initial_name,
                path: Some(initial_path),
                epistia: Arc::new(epistia),
            }),
            pool: RwLock::new(HashMap::new()),
            view: Mutex::new(None),
        }
    }

    /// Strict name validation to prevent path traversal (`..`, `/`, `\`, spaces).
    pub fn is_valid_db_name(name: &str) -> bool {
        !name.is_empty()
            && name.len() <= 64
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    }

    pub async fn active_epistia(&self) -> Arc<Epistia> {
        self.active.read().await.epistia.clone()
    }

    pub async fn active_info(&self) -> (String, Option<PathBuf>, Arc<Epistia>) {
        let a = self.active.read().await;
        (a.name.clone(), a.path.clone(), a.epistia.clone())
    }

    /// Stateless per-call database & namespace resolver (multi-agent / subagent safe).
    ///
    /// Never mutates global `active` state:
    /// - When `db` is `None` (or equals the active DB), uses the active handle directly.
    /// - When `db` names another registered alias or `<db_dir>/<name>.db`, opens/caches it
    ///   in `self.pool` without switching the active workspace for other callers.
    /// - When `namespace` is `Some(ns)`, returns a zero-cost `with_namespace(ns)` scoped view.
    pub async fn resolve_context(
        &self,
        db: Option<&str>,
        namespace: Option<&str>,
    ) -> Result<(String, Option<PathBuf>, Arc<Epistia>), String> {
        let req_db = db.map(str::trim).filter(|s| !s.is_empty());
        let req_ns = namespace.map(str::trim).filter(|s| !s.is_empty());

        let (name, path, base_epistia) = {
            let (cur_name, cur_path, cur_ep) = self.active_info().await;
            match req_db {
                None => (cur_name, cur_path, cur_ep),
                Some(target) if target == cur_name => (cur_name, cur_path, cur_ep),
                Some(target) => {
                    let cached = self.pool.read().await.get(target).cloned();
                    if let Some((p, ep)) = cached {
                        (target.to_string(), Some(p), ep)
                    } else {
                        let target_path = if let Some(aliased) = self.aliases.get(target) {
                            aliased.clone()
                        } else {
                            if !Self::is_valid_db_name(target) {
                                return Err(format!(
                                    "invalid db name '{target}': use only ASCII letters, digits, '-' and '_'"
                                ));
                            }
                            let Some(dir) = &self.db_dir else {
                                return Err(format!(
                                    "database '{target}' is not a known alias and no --db-dir is configured"
                                ));
                            };
                            dir.join(format!("{target}.db"))
                        };
                        if !target_path.exists() {
                            return Err(format!(
                                "database '{target}' does not exist at {} (use epistia_workspace switch with create=true first)",
                                target_path.display()
                            ));
                        }
                        let mut builder = Epistia::builder().sqlite(&target_path);
                        if let Ok(peek) = epistia::SqliteStore::open(&target_path) {
                            if let Ok(nss) = peek.namespaces() {
                                if nss.len() == 1 {
                                    builder = builder.namespace(&nss[0]);
                                }
                            }
                        }
                        let opened = Arc::new(
                            builder
                                .build()
                                .await
                                .map_err(|e| format!("failed to open db '{target}': {e}"))?,
                        );
                        self.pool
                            .write()
                            .await
                            .insert(target.to_string(), (target_path.clone(), opened.clone()));
                        (target.to_string(), Some(target_path), opened)
                    }
                }
            }
        };

        let scoped = match req_ns {
            Some(ns) if ns != base_epistia.namespace() => Arc::new(base_epistia.with_namespace(ns)),
            _ => base_epistia,
        };
        Ok((name, path, scoped))
    }

    /// Resolve a working directory (`cwd`) to the best matching Epistia project database.
    pub async fn resolve_for_cwd(&self, cwd: &str) -> Value {
        let raw_path = Path::new(cwd.trim());
        let mut candidates: Vec<String> = Vec::new();
        let normalize = |s: &str| -> String {
            s.trim()
                .to_ascii_lowercase()
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                        c
                    } else {
                        '-'
                    }
                })
                .collect::<String>()
                .trim_matches('-')
                .to_string()
        };

        if let Some(name) = raw_path.file_name().and_then(|s| s.to_str()) {
            let norm = normalize(name);
            if Self::is_valid_db_name(&norm) {
                candidates.push(norm);
            }
        }
        // Walk up to find a git root directory name as well
        let mut cur = Some(raw_path);
        while let Some(dir) = cur {
            if dir.join(".git").exists() {
                if let Some(name) = dir.file_name().and_then(|s| s.to_str()) {
                    let norm = normalize(name);
                    if Self::is_valid_db_name(&norm) && !candidates.contains(&norm) {
                        candidates.push(norm);
                    }
                }
                break;
            }
            cur = dir.parent();
        }

        let dbs = self.list_databases().await;
        let mut matched: Option<String> = None;
        for cand in &candidates {
            if let Some(found) = dbs.iter().find(|d| {
                d.get("name")
                    .and_then(Value::as_str)
                    .map(|n| n.eq_ignore_ascii_case(cand))
                    .unwrap_or(false)
            }) {
                matched = found.get("name").and_then(Value::as_str).map(str::to_string);
                break;
            }
        }
        let suggested = candidates.first().cloned().unwrap_or_else(|| "default".into());
        let (active_db, _, _) = self.active_info().await;
        json!({
            "cwd": cwd.trim(),
            "matched_db": matched,
            "exists": matched.is_some(),
            "suggested_db": suggested,
            "active_db": active_db,
        })
    }

    pub fn db_dir(&self) -> Option<&Path> {
        self.db_dir.as_deref()
    }

    /// List all available databases (managed `--db-dir` files + explicit aliases).
    pub async fn list_databases(&self) -> Vec<Value> {
        let active_name = self.active.read().await.name.clone();
        let mut by_name: HashMap<String, (PathBuf, &'static str)> = HashMap::new();

        if let Some(dir) = &self.db_dir {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if !p.is_file() {
                        continue;
                    }
                    let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                        continue;
                    };
                    if !fname.ends_with(".db") || fname.ends_with(".manage.db") {
                        continue;
                    }
                    let stem = &fname[..fname.len() - 3];
                    if Self::is_valid_db_name(stem) {
                        by_name.insert(stem.to_string(), (p, "db_dir"));
                    }
                }
            }
        }
        for (name, path) in &self.aliases {
            by_name.insert(name.clone(), (path.clone(), "alias"));
        }

        let mut list: Vec<(String, PathBuf, &'static str)> = by_name
            .into_iter()
            .map(|(n, (p, src))| (n, p, src))
            .collect();
        list.sort_by(|a, b| a.0.cmp(&b.0));

        list.into_iter()
            .map(|(name, path, source)| {
                let exists = path.exists();
                let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                let has_sidecar = ["yaml", "yml", "toml"].iter().any(|ext| {
                    let mut s = path.as_os_str().to_os_string();
                    s.push(format!(".{ext}"));
                    PathBuf::from(s).exists()
                });
                json!({
                    "name": name,
                    "path": path.display().to_string(),
                    "source": source,
                    "exists": exists,
                    "size_bytes": size_bytes,
                    "has_sidecar": has_sidecar,
                    "active": name == active_name,
                })
            })
            .collect()
    }

    pub async fn namespaces_in_active(&self) -> Vec<String> {
        let c = self.active_epistia().await;
        let mut ns = epistia_view::service::namespaces(&c).await;
        let cur = c.namespace().to_string();
        if !ns.contains(&cur) {
            ns.push(cur);
            ns.sort();
        }
        ns
    }

    /// Return current workspace status (active db, namespace, available dbs, view status).
    pub async fn status(&self) -> Value {
        let (name, path, c) = self.active_info().await;
        let dbs = self.list_databases().await;
        let namespaces = self.namespaces_in_active().await;
        let view = self.view_status().await;
        json!({
            "active_db": name,
            "active_path": path.as_ref().map(|p| p.display().to_string()),
            "active_namespace": c.namespace(),
            "active_profile": c.active_profile(),
            "fallback_profile": c.fallback_profile(),
            "available_profiles": c.available_profiles(),
            "embedder": c.embedder().map(|e| e.model()),
            "judge": c.judge_provider().map(|j| j.model()),
            "default_margin": c.default_margin(),
            "namespaces": namespaces,
            "db_dir": self.db_dir.as_ref().map(|d| d.display().to_string()),
            "databases": dbs,
            "view": view,
        })
    }

    /// Switch active database and/or namespace (backwards-compatible wrapper).
    pub async fn switch(
        &self,
        db: Option<&str>,
        namespace: Option<&str>,
        create: bool,
    ) -> Result<Value, String> {
        self.switch_with_profile(db, namespace, None, create).await
    }

    /// Switch active database, namespace, and/or hybrid provider profile.
    pub async fn switch_with_profile(
        &self,
        db: Option<&str>,
        namespace: Option<&str>,
        profile: Option<&str>,
        create: bool,
    ) -> Result<Value, String> {
        let (cur_name, cur_path, cur_epistia) = self.active_info().await;
        let target_name = db.unwrap_or(&cur_name).trim();
        if target_name.is_empty() {
            return Err("db name cannot be empty".into());
        }

        let target_path = if target_name == cur_name {
            match cur_path {
                Some(p) => p,
                None => {
                    return Err(
                        "cannot switch database/namespace on an in-memory store; start epistia-mcp with a file path or --db-dir"
                            .into(),
                    );
                }
            }
        } else if let Some(aliased) = self.aliases.get(target_name) {
            aliased.clone()
        } else {
            if !Self::is_valid_db_name(target_name) {
                return Err(format!(
                    "invalid db name '{target_name}': use only ASCII letters, digits, '-' and '_'"
                ));
            }
            let Some(dir) = &self.db_dir else {
                return Err(format!(
                    "database '{target_name}' is not a known alias and no --db-dir is configured"
                ));
            };
            dir.join(format!("{target_name}.db"))
        };

        let mut created = false;
        let mut sidecar_copied = false;
        if !target_path.exists() {
            if !create {
                return Err(format!(
                    "database '{target_name}' does not exist at {} (pass create=true to initialize a new project database)",
                    target_path.display()
                ));
            }
            if let Some(parent) = target_path.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create db directory {}: {e}", parent.display()))?;
            }
            // Inherit <db_dir>/default.yaml if the new db has no sidecar yet.
            let target_sidecar = {
                let mut s = target_path.as_os_str().to_os_string();
                s.push(".yaml");
                PathBuf::from(s)
            };
            if !target_sidecar.exists() {
                if let Some(dir) = &self.db_dir {
                    for candidate in ["default.yaml", "default.yml"] {
                        let src = dir.join(candidate);
                        if src.exists() {
                            std::fs::copy(&src, &target_sidecar).map_err(|e| {
                                format!("failed to copy default sidecar {}: {e}", src.display())
                            })?;
                            sidecar_copied = true;
                            break;
                        }
                    }
                }
            }
            created = true;
        }

        // Flush usage on the outgoing store before switching.
        cur_epistia.store().flush_usage().await;

        let mut builder = Epistia::builder().sqlite(&target_path);
        if let Some(p) = profile.map(str::trim).filter(|s| !s.is_empty()) {
            builder = builder.profile(p);
        }
        if let Some(ns) = namespace.map(str::trim).filter(|s| !s.is_empty()) {
            builder = builder.namespace(ns);
        } else if target_name == cur_name {
            builder = builder.namespace(cur_epistia.namespace());
        } else {
            // If the target DB already has exactly one namespace, pick it automatically
            // (so switching to `arxiv` lands straight in `arxiv` without needing to guess!).
            if target_path.exists() {
                if let Ok(peek) = epistia::SqliteStore::open(&target_path) {
                    if let Ok(nss) = peek.namespaces() {
                        if nss.len() == 1 {
                            builder = builder.namespace(&nss[0]);
                        }
                    }
                }
            }
        }

        let new_epistia = builder
            .build()
            .await
            .map_err(|e| format!("failed to open db '{target_name}': {e}"))?;

        // Seed cached judge_caps from the previous store if same judge model and
        // the new store doesn't have caps cached yet (zero discovery delay!).
        if let (Some(prev_j), Some(new_j)) = (cur_epistia.judge_provider(), new_epistia.judge_provider())
        {
            if prev_j.model() == new_j.model()
                && new_epistia.store().judge_caps(new_j.model()).await.ok().flatten().is_none()
            {
                if let Ok(Some(caps)) = cur_epistia.store().judge_caps(prev_j.model()).await {
                    let _ = new_epistia.store().set_judge_caps(new_j.model(), &caps).await;
                }
            }
        }

        {
            let arc = Arc::new(new_epistia);
            let mut active = self.active.write().await;
            active.name = target_name.to_string();
            active.path = Some(target_path.clone());
            active.epistia = arc.clone();
            self.pool
                .write()
                .await
                .insert(target_name.to_string(), (target_path.clone(), arc));
        }

        let mut out = self.status().await;
        if let Some(obj) = out.as_object_mut() {
            obj.insert("switched".into(), json!(true));
            obj.insert("created".into(), json!(created));
            obj.insert("sidecar_copied".into(), json!(sidecar_copied));
        }
        Ok(out)
    }

    pub async fn view_status(&self) -> Value {
        let guard = self.view.lock().await;
        match guard.as_ref() {
            Some(v) if !v.handle.is_finished() => {
                let ns = self.active.read().await.epistia.namespace().to_string();
                json!({
                    "running": true,
                    "port": v.port,
                    "db": v.db_name,
                    "allow_debug": v.allow_debug,
                    "url": format!("http://127.0.0.1:{}/?ns={ns}", v.port),
                })
            }
            _ => json!({ "running": false }),
        }
    }

    /// Start (or restart onto the active database) an in-process Epistia View
    /// server bound strictly to `127.0.0.1` (VD8).
    pub async fn open_view(
        &self,
        requested_port: Option<u16>,
        allow_debug: bool,
    ) -> Result<Value, String> {
        let (db_name, db_path, epistia) = self.active_info().await;
        let ns = epistia.namespace().to_string();
        let namespaces = self.namespaces_in_active().await;

        let mut guard = self.view.lock().await;
        let mut was_running = false;

        if let Some(existing) = guard.as_ref() {
            if !existing.handle.is_finished() {
                let port_matches = requested_port.map(|p| p == existing.port).unwrap_or(true);
                if existing.db_name == db_name && existing.allow_debug == allow_debug && port_matches
                {
                    return Ok(json!({
                        "running": true,
                        "restarted": false,
                        "port": existing.port,
                        "db": db_name,
                        "path": db_path.as_ref().map(|p| p.display().to_string()),
                        "namespace": ns,
                        "namespaces": namespaces,
                        "allow_debug": allow_debug,
                        "url": format!("http://127.0.0.1:{}/?ns={ns}", existing.port),
                    }));
                }
                was_running = true;
            }
        }

        // Stop previous in-process viewer cleanly so its port is released before re-binding.
        if let Some(mut old) = guard.take() {
            if let Some(tx) = old.shutdown.take() {
                let _ = tx.send(());
            }
            let _ = tokio::time::timeout(std::time::Duration::from_secs(2), &mut old.handle).await;
        }

        // Bind strictly to localhost (VD8). When no explicit port was requested,
        // try 8090..=8099 and finally an ephemeral port so an external process on
        // 8090 never blocks launching the viewer.
        let listener = if let Some(p) = requested_port {
            tokio::net::TcpListener::bind(("127.0.0.1", p))
                .await
                .map_err(|e| format!("failed to bind Epistia View on 127.0.0.1:{p}: {e}"))?
        } else {
            let mut bound = None;
            for candidate in 8090u16..=8099 {
                if let Ok(l) = tokio::net::TcpListener::bind(("127.0.0.1", candidate)).await {
                    bound = Some(l);
                    break;
                }
            }
            match bound {
                Some(l) => l,
                None => tokio::net::TcpListener::bind(("127.0.0.1", 0))
                    .await
                    .map_err(|e| format!("failed to bind Epistia View on localhost: {e}"))?,
            }
        };

        let actual_port = listener
            .local_addr()
            .map_err(|e| format!("local_addr error: {e}"))?
            .port();

        let app = epistia_view::router(
            epistia.clone(),
            epistia_view::Options {
                token: None,
                allow_debug,
                core_path: db_path.clone(),
                db_dir: None,
            },
        );

        let (tx, rx) = oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = rx.await;
                })
                .await;
        });

        *guard = Some(ViewServer {
            port: actual_port,
            db_name: db_name.clone(),
            allow_debug,
            shutdown: Some(tx),
            handle,
        });

        Ok(json!({
            "running": true,
            "restarted": was_running,
            "port": actual_port,
            "db": db_name,
            "path": db_path.as_ref().map(|p| p.display().to_string()),
            "namespace": ns,
            "namespaces": namespaces,
            "allow_debug": allow_debug,
            "url": format!("http://127.0.0.1:{actual_port}/?ns={ns}"),
        }))
    }

    pub async fn stop_view(&self) -> Value {
        let mut guard = self.view.lock().await;
        if let Some(mut old) = guard.take() {
            if let Some(tx) = old.shutdown.take() {
                let _ = tx.send(());
            }
            let _ = tokio::time::timeout(std::time::Duration::from_secs(2), &mut old.handle).await;
            json!({ "running": false, "stopped": true, "port": old.port, "db": old.db_name })
        } else {
            json!({ "running": false, "stopped": false })
        }
    }
}
