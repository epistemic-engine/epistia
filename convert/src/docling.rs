//! Docling Serve HTTP converter backend (`POST /v1/convert/file`).
//!
//! Uses a tiny pure-Rust RFC-2046 `multipart/form-data` body builder over `reqwest`
//! (no extra crates or feature flags required).

use std::time::{Duration, Instant};

use async_trait::async_trait;
use reqwest::header::CONTENT_TYPE;
use serde_json::Value;

use crate::{sha256_hex, ConvertedDoc, Converter};

pub const DEFAULT_DOCLING_URL: &str = "http://127.0.0.1:5001";
pub const DEFAULT_DOCLING_TIMEOUT_SECS: u64 = 600;

#[derive(Debug, Clone)]
pub struct DoclingConfig {
    pub base_url: String,
    pub do_ocr: bool,
    pub do_table_structure: bool,
    pub timeout_secs: u64,
}

impl Default for DoclingConfig {
    fn default() -> Self {
        let base_url = std::env::var("EPISTIA_DOCLING_URL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_DOCLING_URL.to_string());
        Self {
            base_url,
            do_ocr: false,
            do_table_structure: true,
            timeout_secs: DEFAULT_DOCLING_TIMEOUT_SECS,
        }
    }
}

pub struct DoclingConverter {
    cfg: DoclingConfig,
    client: reqwest::Client,
}

impl DoclingConverter {
    pub fn new(cfg: DoclingConfig) -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(cfg.timeout_secs.max(10)))
            .build()
            .map_err(|e| format!("docling http client: {e}"))?;
        Ok(Self { cfg, client })
    }

    pub fn base_url(&self) -> &str {
        &self.cfg.base_url
    }

    /// Check `GET {base_url}/health`.
    pub async fn health(&self) -> Result<(), String> {
        let url = format!("{}/health", self.cfg.base_url.trim_end_matches('/'));
        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| format!("docling health request ({url}): {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("docling health failed: HTTP {}", resp.status()));
        }
        Ok(())
    }
}

/// Build an RFC-2046 `multipart/form-data` payload containing form fields + one binary file part.
pub fn build_multipart_body(
    boundary: &str,
    fields: &[(&str, &str)],
    file_field: &str,
    filename: &str,
    file_bytes: &[u8],
) -> Vec<u8> {
    let mut body = Vec::with_capacity(file_bytes.len() + 512);
    for (k, v) in fields {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes(),
        );
    }
    let safe_name = filename.replace('"', "_").replace(['\r', '\n'], "");
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        format!(
            "Content-Disposition: form-data; name=\"{file_field}\"; filename=\"{safe_name}\"\r\n\
             Content-Type: application/octet-stream\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(file_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

/// Extract Markdown content and optional warnings from a Docling Serve JSON response.
/// Tolerates both `{"document":{"md_content":...}}` (Docling Serve v1) and
/// `{"documents":[{"md_content":...}]}` / `{"md_content":...}`.
pub fn parse_docling_response(raw: &str) -> Result<(String, Vec<String>), String> {
    let v: Value =
        serde_json::from_str(raw).map_err(|e| format!("docling response JSON parse: {e}"))?;

    if let Some(status) = v.get("status").and_then(Value::as_str) {
        if status.eq_ignore_ascii_case("failure") || status.eq_ignore_ascii_case("error") {
            let detail = v
                .get("errors")
                .map(|e| e.to_string())
                .unwrap_or_else(|| status.to_string());
            return Err(format!("docling conversion failed: {detail}"));
        }
    }

    let md = v
        .pointer("/document/md_content")
        .and_then(Value::as_str)
        .or_else(|| v.pointer("/documents/0/md_content").and_then(Value::as_str))
        .or_else(|| v.get("md_content").and_then(Value::as_str))
        .ok_or_else(|| {
            let preview: String = raw.chars().take(240).collect();
            format!("docling response missing md_content (preview: {preview})")
        })?;

    let mut warnings = Vec::new();
    if let Some(errs) = v.get("errors").and_then(Value::as_array) {
        for err in errs {
            if let Some(s) = err.as_str() {
                warnings.push(s.to_string());
            } else {
                warnings.push(err.to_string());
            }
        }
    }

    Ok((md.to_string(), warnings))
}

#[async_trait]
impl Converter for DoclingConverter {
    fn name(&self) -> &str {
        "docling"
    }

    fn supports_extension(&self, ext_lower: &str) -> bool {
        matches!(
            ext_lower,
            "pdf"
                | "docx"
                | "pptx"
                | "xlsx"
                | "html"
                | "htm"
                | "asciidoc"
                | "adoc"
                | "png"
                | "jpg"
                | "jpeg"
                | "tiff"
                | "bmp"
                | "webp"
        )
    }

    async fn convert_bytes(&self, filename: &str, bytes: &[u8]) -> Result<ConvertedDoc, String> {
        let t0 = Instant::now();
        let sha = sha256_hex(bytes);
        let url = format!("{}/v1/convert/file", self.cfg.base_url.trim_end_matches('/'));
        let boundary = format!("----EpistiaConvert{}", uuid::Uuid::now_v7().simple());
        let ocr = if self.cfg.do_ocr { "true" } else { "false" };
        let tables = if self.cfg.do_table_structure {
            "true"
        } else {
            "false"
        };
        let payload = build_multipart_body(
            &boundary,
            &[
                ("to_formats", "md"),
                ("do_ocr", ocr),
                ("do_table_structure", tables),
            ],
            "files",
            filename,
            bytes,
        );

        let resp = self
            .client
            .post(&url)
            .header(
                CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(payload)
            .send()
            .await
            .map_err(|e| format!("docling convert request ({url}): {e}"))?;

        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| format!("docling response read: {e}"))?;
        if !status.is_success() {
            let preview: String = text.chars().take(300).collect();
            return Err(format!("docling HTTP {status}: {preview}"));
        }

        let (markdown, warnings) = parse_docling_response(&text)?;
        Ok(ConvertedDoc {
            markdown,
            backend: self.name().to_string(),
            source_sha256: sha,
            duration_ms: t0.elapsed().as_millis() as u64,
            warnings,
        })
    }
}
