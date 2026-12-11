//! `epistia-convert` — Extensible Document-to-Markdown Converter for Epistia.
//!
//! Keeps `epistia-ingest` 100% pure Markdown while providing a pluggable `Converter`
//! trait (starting with `DoclingConverter` over Docling Serve HTTP) with bounded
//! parallel conversion and SHA-256 skip-unchanged caching.

pub mod docling;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub use docling::{
    build_multipart_body, parse_docling_response, DoclingConfig, DoclingConverter,
    DEFAULT_DOCLING_TIMEOUT_SECS, DEFAULT_DOCLING_URL,
};

const CACHE_FILENAME: &str = ".epistia-convert-cache.json";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConvertedDoc {
    pub markdown: String,
    pub backend: String,
    pub source_sha256: String,
    pub duration_ms: u64,
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Pluggable document-to-Markdown converter backend (Docling, Pandoc, MarkItDown, etc.).
#[async_trait]
pub trait Converter: Send + Sync {
    fn name(&self) -> &str;
    fn supports_extension(&self, ext_lower: &str) -> bool;
    async fn convert_bytes(&self, filename: &str, bytes: &[u8]) -> Result<ConvertedDoc, String>;
}

#[derive(Debug, Clone)]
pub struct ConvertOpts {
    /// Output directory for generated `.md` files. When `None`, writes `<stem>.md`
    /// alongside each input file.
    pub out_dir: Option<PathBuf>,
    /// Re-convert even if the input file's SHA-256 matches the cached conversion.
    pub force: bool,
    /// Bounded parallel conversions (default `1` — safe for CPU Docling Serve).
    pub concurrency: usize,
    /// Print per-file progress lines to stderr.
    pub verbose: bool,
}

impl Default for ConvertOpts {
    fn default() -> Self {
        Self {
            out_dir: None,
            force: false,
            concurrency: 1,
            verbose: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConvertFileReport {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub backend: String,
    pub source_sha256: String,
    pub skipped_unchanged: bool,
    pub markdown_chars: usize,
    pub duration_ms: u64,
    pub warnings: Vec<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ConvertBatchReport {
    pub files_total: usize,
    pub files_converted: usize,
    pub files_skipped: usize,
    pub files_failed: usize,
    pub duration_ms: u64,
    pub files: Vec<ConvertFileReport>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct CacheEntry {
    sha256: String,
    backend: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct ConvertCache {
    entries: BTreeMap<String, CacheEntry>,
}

impl ConvertCache {
    fn load(dir: &Path) -> Self {
        let p = dir.join(CACHE_FILENAME);
        std::fs::read_to_string(&p)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    fn save(&self, dir: &Path) -> Result<(), String> {
        let p = dir.join(CACHE_FILENAME);
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(&p, json).map_err(|e| format!("write cache {}: {e}", p.display()))
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let digest = h.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

struct JoinAllOrdered<'a, T> {
    futs: Vec<Option<std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>>>>,
    results: Vec<Option<T>>,
}

impl<'a, T: Unpin> std::future::Future for JoinAllOrdered<'a, T> {
    type Output = Vec<T>;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let this = &mut *self;
        let mut all_done = true;
        for i in 0..this.futs.len() {
            if let Some(fut) = this.futs[i].as_mut() {
                match fut.as_mut().poll(cx) {
                    std::task::Poll::Ready(val) => {
                        this.futs[i] = None;
                        this.results[i] = Some(val);
                    }
                    std::task::Poll::Pending => {
                        all_done = false;
                    }
                }
            }
        }
        if all_done {
            let out = this
                .results
                .iter_mut()
                .map(|r| r.take().expect("completed future result"))
                .collect();
            std::task::Poll::Ready(out)
        } else {
            std::task::Poll::Pending
        }
    }
}

async fn join_all_ordered<'a, T: Unpin>(
    futs: Vec<std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>>>,
) -> Vec<T> {
    let n = futs.len();
    let results = (0..n).map(|_| None).collect();
    JoinAllOrdered {
        futs: futs.into_iter().map(Some).collect(),
        results,
    }
    .await
}

/// Collect all files under `path` supported by `converter` (sorted deterministically).
pub fn collect_supported_files(
    converter: &dyn Converter,
    path: &Path,
) -> Result<Vec<PathBuf>, String> {
    if path.is_file() {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if !converter.supports_extension(&ext) {
            return Err(format!(
                "backend '{}' does not support file extension '.{}' ({})",
                converter.name(),
                ext,
                path.display()
            ));
        }
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(format!("input path does not exist: {}", path.display()));
    }
    let mut out = Vec::new();
    collect_rec(converter, path, &mut out)?;
    out.sort();
    Ok(out)
}

fn collect_rec(converter: &dyn Converter, dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in std::fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let p = entry.path();
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            collect_rec(converter, &p, out)?;
        } else if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
            if converter.supports_extension(&ext.to_ascii_lowercase()) {
                out.push(p);
            }
        }
    }
    Ok(())
}

fn output_path_for(input: &Path, root: &Path, out_dir: Option<&Path>) -> PathBuf {
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "document".to_string());
    match out_dir {
        Some(dir) => {
            if root.is_dir() {
                if let Ok(rel) = input.strip_prefix(root) {
                    let mut target = dir.join(rel);
                    target.set_extension("md");
                    return target;
                }
            }
            dir.join(format!("{stem}.md"))
        }
        None => {
            let mut target = input.to_path_buf();
            target.set_extension("md");
            target
        }
    }
}

/// Convert a single file or a directory of supported documents into pure `.md` files.
/// Uses bounded wave concurrency (`opts.concurrency`) and per-output-dir SHA-256 caching.
pub async fn convert_path(
    converter: &dyn Converter,
    input: &Path,
    opts: &ConvertOpts,
) -> Result<ConvertBatchReport, String> {
    let t0 = Instant::now();
    let files = collect_supported_files(converter, input)?;
    let mut batch = ConvertBatchReport {
        files_total: files.len(),
        ..Default::default()
    };
    if files.is_empty() {
        batch.duration_ms = t0.elapsed().as_millis() as u64;
        return Ok(batch);
    }

    let conc = opts.concurrency.max(1);
    let mut caches: BTreeMap<PathBuf, ConvertCache> = BTreeMap::new();

    struct PendingItem {
        input_path: PathBuf,
        output_path: PathBuf,
        cache_dir: PathBuf,
        cache_key: String,
        filename: String,
        bytes: Vec<u8>,
        sha256: String,
    }

    let mut to_convert: Vec<PendingItem> = Vec::new();

    // 1) Fast local SHA-256 check across all discovered files.
    for file in files {
        let out_path = output_path_for(&file, input, opts.out_dir.as_deref());
        let cache_dir = out_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let cache_key = out_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "document.md".into());

        let bytes = match std::fs::read(&file) {
            Ok(b) => b,
            Err(e) => {
                batch.files_failed += 1;
                batch.files.push(ConvertFileReport {
                    input_path: file,
                    output_path: out_path,
                    backend: converter.name().to_string(),
                    source_sha256: String::new(),
                    skipped_unchanged: false,
                    markdown_chars: 0,
                    duration_ms: 0,
                    warnings: Vec::new(),
                    error: Some(format!("read failed: {e}")),
                });
                continue;
            }
        };
        let sha = sha256_hex(&bytes);
        let cache = caches
            .entry(cache_dir.clone())
            .or_insert_with(|| ConvertCache::load(&cache_dir));

        if !opts.force
            && out_path.is_file()
            && cache
                .entries
                .get(&cache_key)
                .is_some_and(|e| e.sha256 == sha && e.backend == converter.name())
        {
            let md_chars = std::fs::read_to_string(&out_path)
                .map(|s| s.chars().count())
                .unwrap_or(0);
            batch.files_skipped += 1;
            if opts.verbose {
                eprintln!(
                    "epistia-convert SKIP (unchanged): {} -> {}",
                    file.display(),
                    out_path.display()
                );
            }
            batch.files.push(ConvertFileReport {
                input_path: file,
                output_path: out_path,
                backend: converter.name().to_string(),
                source_sha256: sha,
                skipped_unchanged: true,
                markdown_chars: md_chars,
                duration_ms: 0,
                warnings: Vec::new(),
                error: None,
            });
            continue;
        }

        let filename = file
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "document.bin".into());
        to_convert.push(PendingItem {
            input_path: file,
            output_path: out_path,
            cache_dir,
            cache_key,
            filename,
            bytes,
            sha256: sha,
        });
    }

    // 2) Convert remaining files in bounded waves of `conc`, writing `.md` + updating cache sequentially.
    for wave in to_convert.chunks(conc) {
        let wave_results: Vec<Result<ConvertedDoc, String>> = if wave.len() == 1 {
            vec![converter.convert_bytes(&wave[0].filename, &wave[0].bytes).await]
        } else {
            let futs = wave
                .iter()
                .map(|item| {
                    Box::pin(converter.convert_bytes(&item.filename, &item.bytes))
                        as std::pin::Pin<
                            Box<dyn std::future::Future<Output = Result<ConvertedDoc, String>> + Send + '_>,
                        >
                })
                .collect();
            join_all_ordered(futs).await
        };

        for (item, res) in wave.iter().zip(wave_results) {
            match res {
                Ok(doc) => {
                    if let Some(parent) = item.output_path.parent() {
                        std::fs::create_dir_all(parent).map_err(|e| {
                            format!("create_dir_all {}: {e}", parent.display())
                        })?;
                    }
                    std::fs::write(&item.output_path, &doc.markdown).map_err(|e| {
                        format!("write {}: {e}", item.output_path.display())
                    })?;

                    let cache = caches
                        .entry(item.cache_dir.clone())
                        .or_insert_with(|| ConvertCache::load(&item.cache_dir));
                    cache.entries.insert(
                        item.cache_key.clone(),
                        CacheEntry {
                            sha256: item.sha256.clone(),
                            backend: doc.backend.clone(),
                        },
                    );
                    cache.save(&item.cache_dir)?;

                    let md_chars = doc.markdown.chars().count();
                    batch.files_converted += 1;
                    if opts.verbose {
                        eprintln!(
                            "epistia-convert OK ({}): {} -> {} ({} chars, {} ms)",
                            doc.backend,
                            item.input_path.display(),
                            item.output_path.display(),
                            md_chars,
                            doc.duration_ms,
                        );
                    }
                    batch.files.push(ConvertFileReport {
                        input_path: item.input_path.clone(),
                        output_path: item.output_path.clone(),
                        backend: doc.backend,
                        source_sha256: item.sha256.clone(),
                        skipped_unchanged: false,
                        markdown_chars: md_chars,
                        duration_ms: doc.duration_ms,
                        warnings: doc.warnings,
                        error: None,
                    });
                }
                Err(err) => {
                    batch.files_failed += 1;
                    if opts.verbose {
                        eprintln!(
                            "epistia-convert FAIL: {} ({err})",
                            item.input_path.display()
                        );
                    }
                    batch.files.push(ConvertFileReport {
                        input_path: item.input_path.clone(),
                        output_path: item.output_path.clone(),
                        backend: converter.name().to_string(),
                        source_sha256: item.sha256.clone(),
                        skipped_unchanged: false,
                        markdown_chars: 0,
                        duration_ms: 0,
                        warnings: Vec::new(),
                        error: Some(err),
                    });
                }
            }
        }
    }

    batch.duration_ms = t0.elapsed().as_millis() as u64;
    Ok(batch)
}
