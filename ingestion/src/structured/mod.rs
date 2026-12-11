//! Structure-First deterministic ingestion for CSV, TSV, JSON, and XML (`epistia-ingest::structured`).
//!
//! Architecture:
//! 1. **Deterministic intake router ([`detect_input_kind`]):** routes PDF/Office/images to
//!    Docling (`epistia-convert`), routes CSV/TSV/JSON/XML directly to [`ingest_structured`]
//!    (skipping Docling completely!), and routes Markdown/plain text to table-safe `ingest_document`.
//! 2. **Layer 1 ([`ingest_structured`], 0 LLM, 0 Judge):** preserves exact structure, typed values,
//!    footnotes, XPaths, and JSON paths in `layer = "base"` + `node.props` via
//!    [`Epistia::diff_upsert_source`] (giving SHA-256 idempotency, bi-temporal `valid_from`/`valid_until`,
//!    zero-waste embeddings, and a structured `DiffReport`), with automatic `AppStore` overflow
//!    for large tables (`> max_graph_records`).
//! 3. **Layer 2 ([`evaluate_structured_nodes`], optional):** runs 1 compact dataset overview +
//!    caveat extraction for tabular data, or optional Judge-triaged extraction on `narrative` leaf
//!    sections for text-rich XML/JSON.

mod csv_parser;
pub mod evaluate;
mod json_parser;
mod xml_parser;

use epistia::app::AppDocumentInput;
use epistia::{DiffReport, Epistia, SourceVersionInput};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

pub use evaluate::{evaluate_structured_nodes, StructuredEvalReport};

/// Supported deterministic structured formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StructuredFormat {
    Csv,
    Tsv,
    Json,
    Xml,
}

impl StructuredFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            StructuredFormat::Csv => "csv",
            StructuredFormat::Tsv => "tsv",
            StructuredFormat::Json => "json",
            StructuredFormat::Xml => "xml",
        }
    }

    pub fn mime(self) -> &'static str {
        match self {
            StructuredFormat::Csv => "text/csv",
            StructuredFormat::Tsv => "text/tab-separated-values",
            StructuredFormat::Json => "application/json",
            StructuredFormat::Xml => "application/xml",
        }
    }
}

/// Deterministic intake classification returned by [`detect_input_kind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InputKind {
    /// Binary or office document (`.pdf`, `.docx`, `.pptx`, images, etc.) that should pass through Docling.
    BinaryDocument,
    /// Structured data (`.csv`, `.tsv`, `.json`, `.xml`) handled directly without Docling (0 LLM).
    Structured { format: StructuredFormat },
    /// Plain text or Markdown handled directly by table-safe `ingest_document` (no Docling needed).
    MarkdownOrText,
}

/// Controls optional Layer-2 semantic evaluation after deterministic Layer-1 ingest.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StructuredEvalMode {
    /// Deterministic Layer-1 structure only (0 LLM, 0 Judge). Default for `ingest_structured`.
    #[default]
    None,
    /// Run 1 compact LLM call on the dataset root (meaning, units, footnotes/caveats, concept links).
    DatasetOnly,
    /// `DatasetOnly` for tabular data; selective extraction (+ optional Judge triage) on `narrative` leaf nodes for text-rich XML/JSON.
    Auto,
}

/// Options for [`ingest_structured`] and [`evaluate_structured_nodes`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuredIngestOpts {
    pub source_uri: String,
    pub title: Option<String>,
    /// Target overlay layer for deterministic structure (default `"base"`).
    pub layer: String,
    /// Maximum graph records/groups before overflowing full table rows to `epistia::app` (default `250`).
    pub max_graph_records: usize,
    /// Optional explicit grouping column name for CSV/tabular JSON (default: auto-detect 2..=50 unique values).
    pub group_by_column: Option<String>,
    /// Optional Layer-2 evaluation mode (default `StructuredEvalMode::None`).
    pub eval_mode: StructuredEvalMode,
    /// Target overlay layer for Layer-2 semantic evaluation (default `"knowledge"`).
    pub semantic_layer: Option<String>,
    /// ISO-8601 effective date anchor for bi-temporal `valid_from`/`valid_until` (default today UTC).
    pub reference_date: Option<String>,
    /// Minimum character length for classifying an XML/JSON text field as `narrative` (default `120`).
    pub min_narrative_chars: usize,
    /// When true and a Judge is configured, use 1 C1-batched Judge pass to skip boilerplate narrative sections (default `true`).
    pub use_judge_triage: bool,
    /// Run Judge entailment after Layer-2 evaluation (default `false`).
    pub entail: bool,
}

impl Default for StructuredIngestOpts {
    fn default() -> Self {
        Self {
            source_uri: "structured://inline".to_string(),
            title: None,
            layer: "base".to_string(),
            max_graph_records: 250,
            group_by_column: None,
            eval_mode: StructuredEvalMode::None,
            semantic_layer: None,
            reference_date: None,
            min_narrative_chars: 120,
            use_judge_triage: true,
            entail: false,
        }
    }
}

/// Result returned by [`ingest_structured`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuredIngestReport {
    pub format: StructuredFormat,
    pub source_id: String,
    pub root_node_id: String,
    pub unchanged: bool,
    pub nodes_created: usize,
    pub nodes_updated: usize,
    pub nodes_reused: usize,
    pub edges_created: usize,
    pub edges_superseded: usize,
    pub row_count: usize,
    pub grouped_by: Option<String>,
    pub stored_in_app_table: bool,
    pub app_table_key: Option<String>,
    pub content_class: String,
    pub footnotes: Vec<String>,
    pub preamble: Vec<String>,
    pub diff_report: DiffReport,
}

pub(crate) struct ParsedStructuredPayload {
    pub version_input: SourceVersionInput,
    pub root_slug: String,
    pub row_count: usize,
    pub grouped_by: Option<String>,
    pub stored_in_app_table: bool,
    pub app_table_payload: Option<Value>,
    pub content_class: String,
    pub footnotes: Vec<String>,
    pub preamble: Vec<String>,
}

/// Deterministic, 0-LLM intake router (`< 1 ms`).
///
/// Inspects filename extension, magic bytes, and (for UTF-8 text) structural syntax to decide:
/// - `BinaryDocument`: PDF, DOCX, PPTX, images, etc. -> convert via Docling first
/// - `Structured { format }`: CSV, TSV, JSON, XML -> ingest directly via [`ingest_structured`]
/// - `MarkdownOrText`: Markdown / plain text -> ingest directly via table-safe `ingest_document`
pub fn detect_input_kind(filename: Option<&str>, bytes: &[u8]) -> InputKind {
    // 1. Magic-byte detection for binary formats (takes precedence over misleading extensions)
    if bytes.starts_with(b"%PDF-")
        || bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A])
        || bytes.starts_with(&[0xFF, 0xD8, 0xFF])
        || bytes.starts_with(b"PK\x03\x04")
        || bytes.starts_with(&[0xD0, 0xCF, 0x11, 0xE0])
    {
        return InputKind::BinaryDocument;
    }

    // 2. Explicit filename extension
    if let Some(ext) = filename
        .and_then(|f| f.rsplit('.').next())
        .map(|s| s.trim().to_ascii_lowercase())
    {
        match ext.as_str() {
            "csv" => return InputKind::Structured { format: StructuredFormat::Csv },
            "tsv" => return InputKind::Structured { format: StructuredFormat::Tsv },
            "json" => return InputKind::Structured { format: StructuredFormat::Json },
            "xml" | "akn" | "fmx" | "xsd" | "xhtml" => {
                return InputKind::Structured { format: StructuredFormat::Xml };
            }
            "pdf" | "docx" | "doc" | "pptx" | "ppt" | "xlsx" | "xls" | "odt" | "png" | "jpg"
            | "jpeg" | "tif" | "tiff" | "webp" | "bmp" => {
                return InputKind::BinaryDocument;
            }
            "md" | "markdown" | "txt" | "rst" | "adoc" => {
                return InputKind::MarkdownOrText;
            }
            _ => {}
        }
    }

    // 3. Fast UTF-8 content sniff when extension is missing or ambiguous
    let Ok(text) = std::str::from_utf8(bytes) else {
        return InputKind::BinaryDocument;
    };
    let trimmed = text.strip_prefix('\u{feff}').unwrap_or(text).trim();
    if ((trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']')))
        && serde_json::from_str::<Value>(trimmed).is_ok() {
            return InputKind::Structured {
                format: StructuredFormat::Json,
            };
        }
    if trimmed.starts_with("<?xml")
        || (trimmed.starts_with('<') && trimmed.ends_with('>') && roxmltree::Document::parse(trimmed).is_ok())
    {
        return InputKind::Structured {
            format: StructuredFormat::Xml,
        };
    }

    // Consistent multi-column CSV/TSV sniff (require >= 3 lines with identical delimiter count >= 2,
    // and reject Markdown pipe tables!)
    if !trimmed.contains("\n|") && !trimmed.starts_with('|') {
        let non_empty: Vec<&str> = trimmed
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .take(12)
            .collect();
        if non_empty.len() >= 3 {
            for (delim, fmt) in [
                ('\t', StructuredFormat::Tsv),
                (';', StructuredFormat::Csv),
                (',', StructuredFormat::Csv),
            ] {
                let first_c = non_empty[0].matches(delim).count();
                if first_c >= 2 && non_empty.iter().skip(1).take(4).all(|l| l.matches(delim).count() == first_c) {
                    return InputKind::Structured { format: fmt };
                }
            }
        }
    }

    InputKind::MarkdownOrText
}

/// Deterministically ingest CSV, TSV, JSON, or XML into `epistia` (0 LLM, 0 Judge).
///
/// Backed by [`Epistia::diff_upsert_source`]: identical payloads are an instant no-op,
/// v1 → v2 updates reuse unchanged nodes with 0 embedder calls and bi-temporally close
/// removed/changed edges with `valid_until = effective_at`. Tables exceeding
/// `opts.max_graph_records` automatically overflow their full typed rows to `epistia::app`.
pub async fn ingest_structured(
    epistia: &Epistia,
    payload: &str,
    format: StructuredFormat,
    opts: &StructuredIngestOpts,
) -> Result<StructuredIngestReport, String> {
    let effective_at = opts
        .reference_date
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(today_utc_iso);

    let parsed = match format {
        StructuredFormat::Csv | StructuredFormat::Tsv => {
            csv_parser::parse_csv_to_version(payload, format, opts, &effective_at)?
        }
        StructuredFormat::Json => json_parser::parse_json_to_version(payload, opts, &effective_at)?,
        StructuredFormat::Xml => xml_parser::parse_xml_to_version(payload, opts, &effective_at)?,
    };

    let mut version_input = parsed.version_input;
    let mut app_table_key: Option<String> = None;

    // Persist large table overflow in `epistia::app` (isolated from FTS5, embeddings & Louvain!)
    if parsed.stored_in_app_table {
        if let Some(table_val) = parsed.app_table_payload {
            let doc_key = sha256_hex(payload);
            if let Ok(app) = epistia.app() {
                let mut doc_in = AppDocumentInput::new("structured_table", &doc_key);
                doc_in.title = opts
                    .title
                    .clone()
                    .unwrap_or_else(|| opts.source_uri.clone());
                doc_in.data_json = table_val;
                app.put_document(doc_in)
                    .await
                    .map_err(|e| format!("AppStore structured_table write failed: {e}"))?;
                app_table_key = Some(doc_key.clone());
                if let Some(root_spec) = version_input.nodes.first_mut() {
                    if let Some(Value::Object(ref mut m)) = root_spec.props {
                        m.insert("app_doc_key".into(), Value::String(doc_key));
                    }
                }
            }
        }
    }

    let diff = epistia
        .diff_upsert_source(version_input)
        .await
        .map_err(|e| e.to_string())?;

    let root_node_id = epistia
        .store()
        .get_node_by_slug(epistia.namespace(), &parsed.root_slug)
        .await
        .map_err(|e| e.to_string())?
        .and_then(|n| n.id)
        .unwrap_or_default();

    Ok(StructuredIngestReport {
        format,
        source_id: diff.source_id.clone(),
        root_node_id,
        unchanged: diff.unchanged,
        nodes_created: diff.nodes_created,
        nodes_updated: diff.nodes_updated + diff.nodes_props_only,
        nodes_reused: diff.nodes_unchanged,
        edges_created: diff.edges_added,
        edges_superseded: diff.edges_superseded,
        row_count: parsed.row_count,
        grouped_by: parsed.grouped_by,
        stored_in_app_table: parsed.stored_in_app_table,
        app_table_key,
        content_class: parsed.content_class,
        footnotes: parsed.footnotes,
        preamble: parsed.preamble,
        diff_report: diff,
    })
}

pub(crate) fn sha256_hex(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    format!("{:x}", h.finalize())
}

pub(crate) fn stable_short_hash(s: &str) -> String {
    sha256_hex(s).chars().take(12).collect()
}

pub(crate) fn make_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(64));
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('-');
        }
        if out.len() >= 64 {
            break;
        }
    }
    out.trim_matches('-').to_string()
}

fn today_utc_iso() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    // Civil date from Unix days (Howard Hinnant algorithm — zero external chrono dep needed!)
    let z = secs.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if m <= 2 { y + 1 } else { y };
    format!("{yr:04}-{m:02}-{d:02}")
}
