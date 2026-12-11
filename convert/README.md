# `epistia-convert` — Pluggable Document-to-Markdown Converter

`epistia-convert` converts binary and web documents (PDF, DOCX, PPTX, XLSX, HTML, AsciiDoc) into clean Markdown so `epistia-ingest` stays 100% pure Markdown-in.

## Features

- **Pluggable `Converter` trait:** swap or combine backends (Docling Serve, Pandoc, MarkItDown, custom parsers).
- **`DoclingConverter`:** pure-Rust RFC-2046 multipart client targeting Docling Serve (`POST /v1/convert/file`, default `http://127.0.0.1:5001` or `EPISTIA_DOCLING_URL`).
- **SHA-256 skip-unchanged cache (`.epistia-convert-cache.json`):** avoids re-converting identical source files across repeated runs.
- **Bounded parallel directory conversion:** safe defaults for CPU-bound servers (`--concurrency 1`).

## CLI Usage

```bash
# Convert a single PDF to Markdown
epistia-convert ./paper.pdf -o ./paper.md

# Batch-convert a folder of PDFs/DOCX files into ./markdown/
epistia-convert ./inbox/ --out-dir ./markdown/ --docling-url http://127.0.0.1:5001
```

## Implementing a Custom Converter

```rust
use async_trait::async_trait;
use epistia_convert::{ConvertedDoc, Converter};

struct PlainTextConverter;

#[async_trait]
impl Converter for PlainTextConverter {
    fn name(&self) -> &str { "plaintext" }
    fn supports_extension(&self, ext: &str) -> bool { ext == "txt" }
    async fn convert_bytes(&self, _name: &str, bytes: &[u8]) -> Result<ConvertedDoc, String> {
        Ok(ConvertedDoc {
            markdown: String::from_utf8_lossy(bytes).into_owned(),
            backend: "plaintext".into(),
            source_sha256: epistia_convert::sha256_hex(bytes),
            duration_ms: 0,
            warnings: vec![],
        })
    }
}
```
