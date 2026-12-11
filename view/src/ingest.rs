//! Ingest Studio backend: upload files from disk, fetch URLs, or paste Markdown,
//! convert non-Markdown documents via `epistia-convert` (Docling Serve, with pure-Rust
//! HTML fallback), and stream live per-unit progress through `epistia-ingest`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use epistia::{Epistia, VariantLinkOpts};
use epistia_convert::{Converter, DoclingConfig, DoclingConverter};
use epistia_ingest::{
    build_llm, detect_input_kind, evaluate_structured_nodes, ingest_document_with_progress,
    ingest_structured, update_document_with_progress, verify_pending_with_concurrency, IngestOpts,
    InputKind, LlmConfig, StructuredEvalMode, StructuredIngestOpts,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

const MAX_JOBS_RETAINED: usize = 50;
const MAX_URL_BYTES: usize = 50 * 1024 * 1024;

#[derive(Debug, Clone, Deserialize)]
pub struct IngestRequestOpts {
    pub ns: Option<String>,
    pub layer: Option<String>,
    pub title: Option<String>,
    pub reference_date: Option<String>,
    #[serde(default = "default_max_unit_chars")]
    pub max_unit_chars: usize,
    #[serde(default = "default_true")]
    pub semantic_chunking: bool,
    #[serde(default = "default_concurrency")]
    pub concurrency: usize,
    #[serde(default = "default_true")]
    pub entail: bool,
    #[serde(default = "default_concurrency")]
    pub entail_concurrency: usize,
    #[serde(default)]
    pub check_contradictions: bool,
    #[serde(default = "default_true")]
    pub link_variants: bool,
    #[serde(default)]
    pub force: bool,
    #[serde(default)]
    pub update_existing: bool,
}

fn default_max_unit_chars() -> usize {
    8000
}
fn default_concurrency() -> usize {
    2
}
fn default_true() -> bool {
    true
}

impl Default for IngestRequestOpts {
    fn default() -> Self {
        Self {
            ns: None,
            layer: None,
            title: None,
            reference_date: None,
            max_unit_chars: default_max_unit_chars(),
            semantic_chunking: true,
            concurrency: default_concurrency(),
            entail: true,
            entail_concurrency: default_concurrency(),
            check_contradictions: false,
            link_variants: true,
            force: false,
            update_existing: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct UploadedFile {
    pub filename: String,
    pub content_type: Option<String>,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, Serialize)]
pub struct IngestJob {
    pub id: String,
    pub kind: String,
    pub namespace: String,
    pub title: String,
    pub uri: String,
    pub status: String,
    pub files_total: usize,
    pub files_done: usize,
    pub units_done: usize,
    pub units_total: usize,
    pub current_item: String,
    pub current_heading: String,
    pub nodes_created: usize,
    pub nodes_reused: usize,
    pub edges_proposed: usize,
    pub edges_confirmed: usize,
    pub edges_rejected: usize,
    pub edges_flagged: usize,
    pub variants_linked: usize,
    pub skipped_unchanged: usize,
    pub logs: Vec<String>,
    pub error: Option<String>,
    pub created_at: String,
    pub duration_ms: u64,
}

#[derive(Clone, Default)]
pub struct IngestManager {
    jobs: Arc<Mutex<Vec<IngestJob>>>,
}

impl IngestManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn list(&self) -> Vec<IngestJob> {
        let guard = self.jobs.lock().expect("ingest jobs lock");
        guard.iter().rev().cloned().collect()
    }

    pub fn get(&self, id: &str) -> Option<IngestJob> {
        let guard = self.jobs.lock().expect("ingest jobs lock");
        guard.iter().find(|j| j.id == id).cloned()
    }

    fn push_job(&self, job: IngestJob) -> String {
        let id = job.id.clone();
        let mut guard = self.jobs.lock().expect("ingest jobs lock");
        guard.push(job);
        if guard.len() > MAX_JOBS_RETAINED {
            let drain = guard.len() - MAX_JOBS_RETAINED;
            guard.drain(0..drain);
        }
        id
    }

    fn update(&self, id: &str, f: impl FnOnce(&mut IngestJob)) {
        let mut guard = self.jobs.lock().expect("ingest jobs lock");
        if let Some(j) = guard.iter_mut().find(|j| j.id == id) {
            f(j);
        }
    }

    fn log(&self, id: &str, msg: impl Into<String>) {
        let line = msg.into();
        self.update(id, |j| {
            if j.logs.len() >= 200 {
                j.logs.remove(0);
            }
            j.logs.push(line);
        });
    }

    pub async fn status(&self, epistia: &Epistia, core_path: Option<&Path>, allow_debug: bool) -> Value {
        let db_path = core_path
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("epistia.db"));
        let (llm_cfg, fallback_cfg, _) =
            LlmConfig::load_with_fallback(&db_path, epistia.active_profile());

        let docling_cfg = DoclingConfig {
            timeout_secs: 2,
            ..DoclingConfig::default()
        };
        let docling_url = docling_cfg.base_url.clone();
        let docling_online = match DoclingConverter::new(docling_cfg) {
            Ok(conv) => tokio::time::timeout(Duration::from_millis(1500), conv.health())
                .await
                .map(|r| r.is_ok())
                .unwrap_or(false),
            Err(_) => false,
        };

        json!({
            "allow_debug": allow_debug,
            "llm": {
                "model": llm_cfg.model,
                "base_url": llm_cfg.base_url,
                "fallback_model": fallback_cfg.as_ref().map(|f| f.model.clone()),
            },
            "docling": {
                "url": docling_url,
                "online": docling_online,
            },
            "judge": epistia.judge_provider().map(|j| j.model().to_string()),
            "embedder": epistia.embedder().map(|e| e.model().to_string()),
            "active_jobs": self.list().into_iter().filter(|j| !matches!(j.status.as_str(), "done" | "failed")).count(),
        })
    }

    pub fn spawn_files(
        &self,
        epistia: Arc<Epistia>,
        core_path: Option<PathBuf>,
        namespace: String,
        files: Vec<UploadedFile>,
        opts: IngestRequestOpts,
    ) -> String {
        let title = opts.title.clone().filter(|s| !s.trim().is_empty()).unwrap_or_else(|| {
            if files.len() == 1 {
                file_stem_title(&files[0].filename)
            } else {
                format!("{} uploaded files", files.len())
            }
        });
        let uri = if files.len() == 1 {
            format!("upload://{}", files[0].filename)
        } else {
            format!("upload://batch/{}-files", files.len())
        };
        let job_id = self.push_job(new_job("file", &namespace, &title, &uri, files.len()));
        let mgr = self.clone();
        let id = job_id.clone();

        tokio::spawn(async move {
            let t0 = Instant::now();
            if let Err(err) = run_files_job(&mgr, &id, epistia, core_path, &namespace, files, opts).await {
                mgr.update(&id, |j| {
                    j.status = "failed".into();
                    j.error = Some(err.clone());
                    j.duration_ms = t0.elapsed().as_millis() as u64;
                });
                mgr.log(&id, format!("ERROR: {err}"));
            } else {
                mgr.update(&id, |j| {
                    j.status = "done".into();
                    j.duration_ms = t0.elapsed().as_millis() as u64;
                });
            }
        });

        job_id
    }

    pub fn spawn_url(
        &self,
        epistia: Arc<Epistia>,
        core_path: Option<PathBuf>,
        namespace: String,
        url: String,
        opts: IngestRequestOpts,
    ) -> String {
        let title = opts
            .title
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| url_fallback_title(&url));
        let job_id = self.push_job(new_job("url", &namespace, &title, &url, 1));
        let mgr = self.clone();
        let id = job_id.clone();

        tokio::spawn(async move {
            let t0 = Instant::now();
            if let Err(err) = run_url_job(&mgr, &id, epistia, core_path, &namespace, &url, opts).await {
                mgr.update(&id, |j| {
                    j.status = "failed".into();
                    j.error = Some(err.clone());
                    j.duration_ms = t0.elapsed().as_millis() as u64;
                });
                mgr.log(&id, format!("ERROR: {err}"));
            } else {
                mgr.update(&id, |j| {
                    j.status = "done".into();
                    j.duration_ms = t0.elapsed().as_millis() as u64;
                });
            }
        });

        job_id
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_text(
        &self,
        epistia: Arc<Epistia>,
        core_path: Option<PathBuf>,
        namespace: String,
        title: String,
        uri: String,
        markdown: String,
        opts: IngestRequestOpts,
    ) -> String {
        let job_id = self.push_job(new_job("text", &namespace, &title, &uri, 1));
        let mgr = self.clone();
        let id = job_id.clone();

        tokio::spawn(async move {
            let t0 = Instant::now();
            let file = UploadedFile {
                filename: format!("{}.md", sanitize_stem(&title)),
                content_type: Some("text/markdown".into()),
                bytes: markdown.into_bytes(),
            };
            let mut opts = opts;
            opts.title = Some(title);
            if let Err(err) = run_single_doc_job(
                &mgr,
                &id,
                epistia,
                core_path,
                &namespace,
                &uri,
                file,
                opts,
            )
            .await
            {
                mgr.update(&id, |j| {
                    j.status = "failed".into();
                    j.error = Some(err.clone());
                    j.duration_ms = t0.elapsed().as_millis() as u64;
                });
                mgr.log(&id, format!("ERROR: {err}"));
            } else {
                mgr.update(&id, |j| {
                    j.status = "done".into();
                    j.duration_ms = t0.elapsed().as_millis() as u64;
                });
            }
        });

        job_id
    }
}

fn new_job(kind: &str, ns: &str, title: &str, uri: &str, files_total: usize) -> IngestJob {
    IngestJob {
        id: uuid::Uuid::now_v7().to_string(),
        kind: kind.to_string(),
        namespace: ns.to_string(),
        title: title.to_string(),
        uri: uri.to_string(),
        status: "queued".to_string(),
        files_total,
        files_done: 0,
        units_done: 0,
        units_total: 0,
        current_item: String::new(),
        current_heading: String::new(),
        nodes_created: 0,
        nodes_reused: 0,
        edges_proposed: 0,
        edges_confirmed: 0,
        edges_rejected: 0,
        edges_flagged: 0,
        variants_linked: 0,
        skipped_unchanged: 0,
        logs: Vec::new(),
        error: None,
        created_at: epistia::now_utc_iso(),
        duration_ms: 0,
    }
}

fn build_ingest_llm(
    epistia: &Epistia,
    core_path: Option<&Path>,
) -> Result<(Arc<dyn epistia_ingest::Llm>, String), String> {
    let db_path = core_path
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("epistia.db"));
    let (llm_cfg, fallback_cfg, cooldown) =
        LlmConfig::load_with_fallback(&db_path, epistia.active_profile());
    let label = match &fallback_cfg {
        Some(fb) => format!("{} (fallback: {})", llm_cfg.model, fb.model),
        None => llm_cfg.model.clone(),
    };
    let llm = build_llm(llm_cfg, fallback_cfg, cooldown)?;
    Ok((llm.into(), label))
}

fn to_ingest_opts(req: &IngestRequestOpts) -> IngestOpts {
    let layer = req
        .layer
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(epistia::DEFAULT_LAYER)
        .to_string();
    IngestOpts {
        max_unit_chars: req.max_unit_chars.clamp(1000, 32_000),
        semantic_chunking: req.semantic_chunking,
        concurrency: req.concurrency.clamp(1, 6),
        skip_unchanged: !req.force,
        reference_date: req
            .reference_date
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from),
        layer,
        verbose: false,
        ..IngestOpts::default()
    }
}

async fn run_files_job(
    mgr: &IngestManager,
    id: &str,
    epistia: Arc<Epistia>,
    core_path: Option<PathBuf>,
    namespace: &str,
    files: Vec<UploadedFile>,
    opts: IngestRequestOpts,
) -> Result<(), String> {
    if files.is_empty() {
        return Err("no files uploaded".into());
    }
    let (llm, llm_label) = build_ingest_llm(&epistia, core_path.as_deref())?;
    mgr.log(id, format!("Extractor LLM: {llm_label} · target ns: {namespace}"));

    let scoped = epistia.with_namespace(namespace);
    let ingest_opts = to_ingest_opts(&opts);
    let mut all_touched: Vec<String> = Vec::new();
    let multi = files.len() > 1;

    for (idx, file) in files.into_iter().enumerate() {
        let uri = format!("upload://{}", file.filename);
        let fallback_title = if !multi {
            opts.title
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| file_stem_title(&file.filename))
        } else {
            file_stem_title(&file.filename)
        };
        mgr.update(id, |j| {
            j.current_item = file.filename.clone();
            j.units_done = 0;
            j.units_total = 0;
        });
        mgr.log(id, format!("[{}/{}] Processing {}", idx + 1, mgr.get(id).map(|j| j.files_total).unwrap_or(1), file.filename));

        if let InputKind::Structured { format } =
            detect_input_kind(Some(&file.filename), &file.bytes)
        {
            mgr.log(
                id,
                format!(
                    "Structured {:?} detected for '{}' — bypassing Docling (deterministic Layer-1 ingest)",
                    format, file.filename
                ),
            );
            let payload = String::from_utf8(file.bytes.clone())
                .map_err(|e| format!("structured file '{}' is not valid UTF-8: {e}", file.filename))?;
            let sopts = StructuredIngestOpts {
                source_uri: uri.clone(),
                title: Some(fallback_title.clone()),
                layer: ingest_opts.layer.clone(),
                eval_mode: StructuredEvalMode::Auto,
                reference_date: ingest_opts.reference_date.clone(),
                entail: opts.entail,
                ..StructuredIngestOpts::default()
            };
            let srep = ingest_structured(&scoped, &payload, format, &sopts).await?;
            mgr.log(
                id,
                format!(
                    "Layer-1 {:?}: +{} nodes ({} reused), +{} edges, rows={}, grouped_by={:?}, app_table={}",
                    srep.format,
                    srep.nodes_created,
                    srep.nodes_reused,
                    srep.edges_created,
                    srep.row_count,
                    srep.grouped_by,
                    srep.stored_in_app_table
                ),
            );
            mgr.update(id, |j| {
                j.nodes_created += srep.nodes_created;
                j.edges_proposed += srep.edges_created;
            });
            all_touched.extend(srep.diff_report.affected_node_ids);

            if !srep.root_node_id.is_empty() && !srep.unchanged {
                match evaluate_structured_nodes(&scoped, llm.as_ref(), &srep.root_node_id, &sopts)
                    .await
                {
                    Ok(erep) => {
                        mgr.log(
                            id,
                            format!(
                                "Layer-2 eval ({}, layer={}): {} llm call(s), {} claims, {} concept links",
                                erep.mode,
                                erep.semantic_layer,
                                erep.llm_calls,
                                erep.claims_created,
                                erep.concept_links_created
                            ),
                        );
                        mgr.update(id, |j| {
                            j.nodes_created += erep.claims_created;
                        });
                    }
                    Err(err) => {
                        mgr.log(id, format!("Layer-2 eval skipped: {err}"));
                    }
                }
            }

            mgr.update(id, |j| {
                j.files_done = idx + 1;
            });
            continue;
        }

        let (markdown, detected_title) = convert_input_to_markdown(mgr, id, &file).await?;
        let doc_title = detected_title.unwrap_or(fallback_title);

        let touched = ingest_and_verify_one(
            mgr,
            id,
            &scoped,
            llm.as_ref(),
            &uri,
            &doc_title,
            &markdown,
            &ingest_opts,
            &opts,
        )
        .await?;
        all_touched.extend(touched);

        mgr.update(id, |j| {
            j.files_done = idx + 1;
        });
    }

    run_post_link_variants(mgr, id, &scoped, &all_touched, &opts).await?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn run_single_doc_job(
    mgr: &IngestManager,
    id: &str,
    epistia: Arc<Epistia>,
    core_path: Option<PathBuf>,
    namespace: &str,
    uri: &str,
    file: UploadedFile,
    opts: IngestRequestOpts,
) -> Result<(), String> {
    let (llm, llm_label) = build_ingest_llm(&epistia, core_path.as_deref())?;
    mgr.log(id, format!("Extractor LLM: {llm_label} · target ns: {namespace}"));
    let scoped = epistia.with_namespace(namespace);
    let ingest_opts = to_ingest_opts(&opts);

    mgr.update(id, |j| {
        j.current_item = file.filename.clone();
    });
    let (markdown, detected_title) = convert_input_to_markdown(mgr, id, &file).await?;
    let doc_title = opts
        .title
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or(detected_title)
        .unwrap_or_else(|| file_stem_title(&file.filename));

    let touched = ingest_and_verify_one(
        mgr,
        id,
        &scoped,
        llm.as_ref(),
        uri,
        &doc_title,
        &markdown,
        &ingest_opts,
        &opts,
    )
    .await?;
    mgr.update(id, |j| {
        j.files_done = 1;
    });
    run_post_link_variants(mgr, id, &scoped, &touched, &opts).await?;
    Ok(())
}

async fn run_url_job(
    mgr: &IngestManager,
    id: &str,
    epistia: Arc<Epistia>,
    core_path: Option<PathBuf>,
    namespace: &str,
    url: &str,
    opts: IngestRequestOpts,
) -> Result<(), String> {
    let trimmed = url.trim();
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        return Err("URL must start with http:// or https://".into());
    }

    mgr.update(id, |j| {
        j.status = "fetching".into();
        j.current_item = trimmed.to_string();
    });
    mgr.log(id, format!("Fetching {trimmed} …"));

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .user_agent("EpistiaStudio/0.5 (+https://github.com/epistemic-engine/epistia)")
        .build()
        .map_err(|e| format!("http client: {e}"))?;

    let resp = client
        .get(trimmed)
        .send()
        .await
        .map_err(|e| format!("fetch failed ({trimmed}): {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(format!("fetch failed: HTTP {status}"));
    }
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());

    let bytes = resp
        .bytes()
        .await
        .map_err(|e| format!("read response body: {e}"))?;
    if bytes.is_empty() {
        return Err("URL returned an empty body".into());
    }
    if bytes.len() > MAX_URL_BYTES {
        return Err(format!(
            "URL body too large ({:.1} MB > 50 MB limit)",
            bytes.len() as f64 / (1024.0 * 1024.0)
        ));
    }

    let filename = infer_url_filename(trimmed, content_type.as_deref());
    mgr.log(
        id,
        format!(
            "Downloaded {:.1} KB ({}) as {}",
            bytes.len() as f64 / 1024.0,
            content_type.as_deref().unwrap_or("unknown"),
            filename
        ),
    );

    let file = UploadedFile {
        filename,
        content_type,
        bytes: bytes.to_vec(),
    };
    run_single_doc_job(mgr, id, epistia, core_path, namespace, trimmed, file, opts).await
}

async fn convert_input_to_markdown(
    mgr: &IngestManager,
    id: &str,
    file: &UploadedFile,
) -> Result<(String, Option<String>), String> {
    let ext = Path::new(&file.filename)
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let ct_lower = file
        .content_type
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();

    let is_plain_md = matches!(ext.as_str(), "md" | "markdown" | "txt")
        || ct_lower.starts_with("text/markdown")
        || ct_lower.starts_with("text/plain");

    if is_plain_md {
        let md = String::from_utf8_lossy(&file.bytes).to_string();
        if md.trim().is_empty() {
            return Err(format!("{} is empty", file.filename));
        }
        mgr.log(
            id,
            format!("Native Markdown ready ({} chars)", md.chars().count()),
        );
        return Ok((md, None));
    }

    let is_html = matches!(ext.as_str(), "html" | "htm") || ct_lower.contains("text/html");
    let html_title = if is_html {
        extract_html_title(&String::from_utf8_lossy(&file.bytes))
    } else {
        None
    };

    mgr.update(id, |j| {
        j.status = "converting".into();
    });

    let cfg = DoclingConfig::default();
    let docling_url = cfg.base_url.clone();
    mgr.log(
        id,
        format!("Converting {} via Docling ({docling_url}) …", file.filename),
    );

    let conv = DoclingConverter::new(cfg)?;
    match conv.convert_bytes(&file.filename, &file.bytes).await {
        Ok(doc) => {
            mgr.log(
                id,
                format!(
                    "Docling converted {} -> {} chars Markdown ({} ms)",
                    file.filename,
                    doc.markdown.chars().count(),
                    doc.duration_ms
                ),
            );
            Ok((doc.markdown, html_title))
        }
        Err(docling_err) if is_html => {
            mgr.log(
                id,
                format!("Docling unavailable ({docling_err}); using built-in HTML-to-Markdown fallback"),
            );
            let raw_html = String::from_utf8_lossy(&file.bytes);
            let md = html_to_markdown(&raw_html);
            if md.trim().is_empty() {
                return Err(format!("HTML page {} contained no readable text", file.filename));
            }
            mgr.log(
                id,
                format!("HTML fallback extracted {} chars Markdown", md.chars().count()),
            );
            Ok((md, html_title))
        }
        Err(docling_err) => Err(format!(
            "Failed to convert {} via Docling ({docling_url}): {docling_err}. Make sure Docling Serve is running or upload Markdown (.md).",
            file.filename
        )),
    }
}

#[allow(clippy::too_many_arguments)]
async fn ingest_and_verify_one(
    mgr: &IngestManager,
    id: &str,
    scoped: &Epistia,
    llm: &dyn epistia_ingest::Llm,
    uri: &str,
    title: &str,
    markdown: &str,
    ingest_opts: &IngestOpts,
    req: &IngestRequestOpts,
) -> Result<Vec<String>, String> {
    mgr.update(id, |j| {
        j.status = "ingesting".into();
        if j.files_total == 1 && !title.is_empty() {
            j.title = title.to_string();
        }
    });

    let mgr_cb = mgr.clone();
    let id_cb = id.to_string();
    let base_nodes = mgr.get(id).map(|j| j.nodes_created).unwrap_or(0);
    let base_reused = mgr.get(id).map(|j| j.nodes_reused).unwrap_or(0);
    let base_edges = mgr.get(id).map(|j| j.edges_proposed).unwrap_or(0);

    let on_progress = move |p: epistia_ingest::IngestProgress| {
        mgr_cb.update(&id_cb, |j| {
            j.units_total = p.units_total;
            j.units_done = p.unit_index;
            j.current_heading = p.heading.clone();
            j.nodes_created = base_nodes + p.nodes_created;
            j.nodes_reused = base_reused + p.nodes_reused;
            j.edges_proposed = base_edges + p.edges_proposed;
        });
        if p.unit_index == 0 {
            mgr_cb.log(&id_cb, format!("Split into {} reading unit(s)", p.units_total));
        } else if let Some(err) = p.error {
            mgr_cb.log(&id_cb, format!("WARN {err}"));
        } else {
            mgr_cb.log(
                &id_cb,
                format!(
                    "Unit {}/{} \"{}\" -> {} nodes, {} edges",
                    p.unit_index, p.units_total, p.heading, p.nodes_created, p.edges_proposed
                ),
            );
        }
    };

    let rep = if req.update_existing {
        update_document_with_progress(
            scoped,
            llm,
            uri,
            title,
            markdown,
            ingest_opts,
            on_progress,
        )
        .await?
    } else {
        ingest_document_with_progress(
            scoped,
            llm,
            uri,
            title,
            markdown,
            ingest_opts,
            on_progress,
        )
        .await?
    };

    if rep.skipped_unchanged {
        mgr.update(id, |j| {
            j.skipped_unchanged += 1;
        });
        mgr.log(id, format!("Skipped unchanged document: {uri} (enable Force to re-ingest)"));
        return Ok(Vec::new());
    }

    if rep.updated_from_source_id.is_some() {
        mgr.log(
            id,
            format!(
                "Updated \"{title}\" (layer={}): {} unchanged units skipped, {} edges superseded, {} recomputed, +{} nodes ({} reused), +{} edges ({} ms)",
                ingest_opts.layer,
                rep.units_skipped_unchanged,
                rep.edges_superseded,
                rep.edges_recomputed,
                rep.nodes_created,
                rep.nodes_reused,
                rep.edges_proposed,
                rep.duration_ms
            ),
        );
    } else {
        mgr.log(
            id,
            format!(
                "Ingested \"{title}\" (layer={}): +{} nodes ({} reused), +{} edges ({} ms)",
                ingest_opts.layer,
                rep.nodes_created,
                rep.nodes_reused,
                rep.edges_proposed,
                rep.duration_ms
            ),
        );
    }

    let mut to_verify = rep.proposed_edge_ids.clone();
    for cid in &rep.corroborated_edge_ids {
        if !to_verify.contains(cid) {
            to_verify.push(cid.clone());
        }
    }
    if req.entail && !to_verify.is_empty() {
        if scoped.judge_provider().is_some() {
            mgr.update(id, |j| {
                j.status = "entailing".into();
            });
            let econc = req.entail_concurrency.clamp(1, 6);
            mgr.log(
                id,
                format!(
                    "Running P1 judge entailment on {} edges ({} proposed, {} corroborated, concurrency={econc}) …",
                    to_verify.len(),
                    rep.proposed_edge_ids.len(),
                    rep.corroborated_edge_ids.len()
                ),
            );
            let vr = verify_pending_with_concurrency(
                scoped,
                Some(&to_verify),
                req.check_contradictions,
                econc,
            )
            .await?;
            mgr.update(id, |j| {
                j.edges_confirmed += vr.confirmed;
                j.edges_rejected += vr.rejected;
                j.edges_flagged += vr.proposed_flagged;
            });
            mgr.log(
                id,
                format!(
                    "Entailment done ({} ms): {} confirmed, {} rejected, {} flagged for review",
                    vr.duration_ms, vr.confirmed, vr.rejected, vr.proposed_flagged
                ),
            );
        } else {
            mgr.log(id, "Skipping P1 entailment: no judge configured");
        }
    }

    Ok(rep.touched_node_ids)
}

async fn run_post_link_variants(
    mgr: &IngestManager,
    id: &str,
    scoped: &Epistia,
    touched: &[String],
    req: &IngestRequestOpts,
) -> Result<(), String> {
    if !req.link_variants || touched.is_empty() || scoped.judge_provider().is_none() {
        return Ok(());
    }
    mgr.update(id, |j| {
        j.status = "linking".into();
    });
    mgr.log(
        id,
        format!("Checking variant_of / alias_of links across {} touched nodes …", touched.len()),
    );
    let rep = scoped
        .link_entity_variants(&VariantLinkOpts {
            focus_node_ids: Some(touched.to_vec()),
            ..Default::default()
        })
        .await
        .map_err(|e| format!("link_entity_variants: {e}"))?;
    let linked = rep.variant_links_created + rep.alias_links_created;
    mgr.update(id, |j| {
        j.variants_linked += linked;
    });
    mgr.log(
        id,
        format!(
            "Variant linking done: +{} variant_of, +{} alias_of ({} candidates judged)",
            rep.variant_links_created, rep.alias_links_created, rep.candidates_judged
        ),
    );
    Ok(())
}

fn file_stem_title(filename: &str) -> String {
    Path::new(filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("document")
        .to_string()
}

fn sanitize_stem(title: &str) -> String {
    let s: String = title
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect();
    let s = s.trim_matches('-');
    if s.is_empty() { "note".into() } else { s.chars().take(48).collect() }
}

fn url_fallback_title(url: &str) -> String {
    let no_q = url.split(['?', '#']).next().unwrap_or(url).trim_end_matches('/');
    let seg = no_q.rsplit('/').next().unwrap_or("web-document");
    let clean = seg.split('.').next().unwrap_or(seg);
    if clean.is_empty() { "web-document".into() } else { clean.to_string() }
}

pub fn infer_url_filename(url: &str, content_type: Option<&str>) -> String {
    let no_q = url.split(['?', '#']).next().unwrap_or(url).trim_end_matches('/');
    let last = no_q.rsplit('/').next().unwrap_or("document");
    let ct = content_type.unwrap_or("").to_ascii_lowercase();

    let has_known_ext = Path::new(last)
        .extension()
        .and_then(|s| s.to_str())
        .map(|e| {
            matches!(
                e.to_ascii_lowercase().as_str(),
                "md" | "markdown" | "txt" | "pdf" | "docx" | "pptx" | "xlsx" | "html" | "htm" | "png" | "jpg" | "jpeg"
            )
        })
        .unwrap_or(false);

    if has_known_ext {
        return last.to_string();
    }

    let ext = if ct.contains("application/pdf") {
        "pdf"
    } else if ct.contains("text/markdown") {
        "md"
    } else if ct.contains("text/plain") {
        "txt"
    } else if ct.contains("wordprocessingml") {
        "docx"
    } else if ct.contains("presentationml") {
        "pptx"
    } else if ct.contains("spreadsheetml") {
        "xlsx"
    } else {
        "html"
    };
    let stem = sanitize_stem(last);
    format!("{stem}.{ext}")
}

fn extract_html_title(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let start = lower.find("<title")?;
    let after_open = html[start..].find('>')? + start + 1;
    let end = lower[after_open..].find("</title>")? + after_open;
    let raw = decode_html_entities(&html[after_open..end]);
    let clean: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if clean.is_empty() { None } else { Some(clean) }
}

/// Lightweight zero-dependency HTML-to-Markdown fallback used when Docling Serve
/// is unreachable and the user ingests an HTML webpage or `.html` file.
pub fn html_to_markdown(html: &str) -> String {
    let mut out = String::with_capacity(html.len() / 2);
    let bytes = html.as_bytes();
    let mut i = 0usize;
    let mut skip_tag: Option<&'static str> = None;

    while i < bytes.len() {
        if bytes[i] == b'<' {
            let Some(rel_end) = html[i..].find('>') else {
                break;
            };
            let tag_inner = html[i + 1..i + rel_end].trim();
            let lower = tag_inner.to_ascii_lowercase();
            let is_close = lower.starts_with('/');
            let name = lower
                .trim_start_matches('/')
                .split(|c: char| c.is_whitespace() || c == '/')
                .next()
                .unwrap_or("");

            if let Some(sk) = skip_tag {
                if is_close && name == sk {
                    skip_tag = None;
                }
                i += rel_end + 1;
                continue;
            }

            if !is_close {
                match name {
                    "script" => skip_tag = Some("script"),
                    "style" => skip_tag = Some("style"),
                    "noscript" => skip_tag = Some("noscript"),
                    "svg" => skip_tag = Some("svg"),
                    "h1" => out.push_str("\n\n# "),
                    "h2" => out.push_str("\n\n## "),
                    "h3" => out.push_str("\n\n### "),
                    "h4" | "h5" | "h6" => out.push_str("\n\n#### "),
                    "p" | "div" | "section" | "article" | "blockquote" | "tr" => out.push_str("\n\n"),
                    "br" => out.push('\n'),
                    "li" => out.push_str("\n- "),
                    "pre" => out.push_str("\n\n```\n"),
                    "td" | "th" => out.push_str(" | "),
                    _ => {}
                }
            } else {
                match name {
                    "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "p" | "div" | "section" | "article" | "blockquote" => {
                        out.push_str("\n\n");
                    }
                    "pre" => out.push_str("\n```\n\n"),
                    _ => {}
                }
            }
            i += rel_end + 1;
        } else {
            let next_lt = html[i..].find('<').map(|d| i + d).unwrap_or(html.len());
            if skip_tag.is_none() {
                let text = decode_html_entities(&html[i..next_lt]);
                out.push_str(&text);
            }
            i = next_lt;
        }
    }

    // Normalize whitespace & collapse excessive blank lines
    let mut lines: Vec<String> = Vec::new();
    let mut blank_run = 0usize;
    for raw_line in out.lines() {
        let collapsed: String = raw_line.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !lines.is_empty() {
                lines.push(String::new());
            }
        } else {
            blank_run = 0;
            lines.push(collapsed);
        }
    }
    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    lines.join("\n")
}

fn decode_html_entities(s: &str) -> String {
    s.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn html_fallback_strips_scripts_and_preserves_headings() {
        let html = r#"
            <html><head><title>Epistia Test Page</title><style>body{color:red}</style></head>
            <body>
              <script>alert('ignore me')</script>
              <h1>Introduction</h1>
              <p>Epistia builds a <b>knowledge graph</b> &amp; verifies edges.</p>
              <ul><li>Item one</li><li>Item two</li></ul>
            </body></html>
        "#;
        assert_eq!(extract_html_title(html).as_deref(), Some("Epistia Test Page"));
        let md = html_to_markdown(html);
        assert!(md.contains("# Introduction"));
        assert!(md.contains("Epistia builds a knowledge graph & verifies edges."));
        assert!(md.contains("- Item one"));
        assert!(!md.contains("alert("));
        assert!(!md.contains("color:red"));
    }

    #[test]
    fn url_filename_infers_pdf_for_arxiv_links() {
        assert_eq!(
            infer_url_filename("https://arxiv.org/pdf/2404.16130", Some("application/pdf")),
            "2404-16130.pdf"
        );
        assert_eq!(
            infer_url_filename("https://raw.githubusercontent.com/u/r/main/README.md", Some("text/plain")),
            "README.md"
        );
        assert_eq!(
            infer_url_filename("https://example.com/blog/post", Some("text/html; charset=utf-8")),
            "post.html"
        );
    }
}
