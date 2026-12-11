//! Offline integration tests for `epistia-convert` (zero network calls).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use epistia_convert::{
    build_multipart_body, convert_path, parse_docling_response, sha256_hex, ConvertOpts,
    ConvertedDoc, Converter,
};

struct MockConverter {
    calls: Arc<AtomicUsize>,
    in_flight: Arc<AtomicUsize>,
    peak_in_flight: Arc<AtomicUsize>,
    delay_ms: u64,
}

impl MockConverter {
    fn new(delay_ms: u64) -> Self {
        Self {
            calls: Arc::new(AtomicUsize::new(0)),
            in_flight: Arc::new(AtomicUsize::new(0)),
            peak_in_flight: Arc::new(AtomicUsize::new(0)),
            delay_ms,
        }
    }
}

#[async_trait]
impl Converter for MockConverter {
    fn name(&self) -> &str {
        "mock-docling"
    }

    fn supports_extension(&self, ext_lower: &str) -> bool {
        matches!(ext_lower, "pdf" | "docx")
    }

    async fn convert_bytes(&self, filename: &str, bytes: &[u8]) -> Result<ConvertedDoc, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let cur = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_in_flight.fetch_max(cur, Ordering::SeqCst);
        if self.delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
        }
        self.in_flight.fetch_sub(1, Ordering::SeqCst);

        let text = String::from_utf8_lossy(bytes);
        Ok(ConvertedDoc {
            markdown: format!("# {filename}\n\n{text}\n"),
            backend: self.name().to_string(),
            source_sha256: sha256_hex(bytes),
            duration_ms: self.delay_ms,
            warnings: Vec::new(),
        })
    }
}

#[tokio::test]
async fn convert_directory_runs_parallel_waves_and_caches_by_sha256() {
    let base = std::env::temp_dir().join(format!("epistia-convert-test-{}", uuid::Uuid::now_v7()));
    let in_dir = base.join("in");
    let out_dir = base.join("out");
    std::fs::create_dir_all(in_dir.join("sub")).unwrap();
    std::fs::write(in_dir.join("a.pdf"), b"alpha pdf content").unwrap();
    std::fs::write(in_dir.join("b.pdf"), b"beta pdf content").unwrap();
    std::fs::write(in_dir.join("sub").join("c.docx"), b"gamma docx content").unwrap();
    std::fs::write(in_dir.join("ignore.txt"), b"ignored plain text").unwrap();

    let conv = MockConverter::new(40);
    let opts = ConvertOpts {
        out_dir: Some(out_dir.clone()),
        force: false,
        concurrency: 3,
        verbose: false,
    };

    // 1) First run: converts all 3 supported files concurrently (peak_in_flight >= 2)
    let r1 = convert_path(&conv, &in_dir, &opts).await.unwrap();
    assert_eq!(r1.files_total, 3);
    assert_eq!(r1.files_converted, 3);
    assert_eq!(r1.files_skipped, 0);
    assert_eq!(r1.files_failed, 0);
    assert!(
        conv.peak_in_flight.load(Ordering::SeqCst) >= 2,
        "expected concurrent conversion with concurrency=3"
    );
    assert_eq!(
        std::fs::read_to_string(out_dir.join("a.md")).unwrap(),
        "# a.pdf\n\nalpha pdf content\n"
    );
    assert!(out_dir.join("sub").join("c.md").is_file());

    // 2) Second run: all 3 skipped via SHA-256 cache (0 converter calls)
    let calls_before = conv.calls.load(Ordering::SeqCst);
    let r2 = convert_path(&conv, &in_dir, &opts).await.unwrap();
    assert_eq!(r2.files_converted, 0);
    assert_eq!(r2.files_skipped, 3);
    assert_eq!(conv.calls.load(Ordering::SeqCst), calls_before);

    // 3) Modify one file -> only that 1 file re-converts
    std::fs::write(in_dir.join("b.pdf"), b"beta pdf content v2").unwrap();
    let r3 = convert_path(&conv, &in_dir, &opts).await.unwrap();
    assert_eq!(r3.files_converted, 1);
    assert_eq!(r3.files_skipped, 2);
    assert!(std::fs::read_to_string(out_dir.join("b.md"))
        .unwrap()
        .contains("v2"));

    // 4) Force re-converts all 3
    let r4 = convert_path(
        &conv,
        &in_dir,
        &ConvertOpts {
            force: true,
            ..opts
        },
    )
    .await
    .unwrap();
    assert_eq!(r4.files_converted, 3);
    assert_eq!(r4.files_skipped, 0);

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn multipart_builder_and_docling_response_parser() {
    let body = build_multipart_body(
        "BOUND123",
        &[("to_formats", "md"), ("do_ocr", "false")],
        "files",
        "paper.pdf",
        b"%PDF-1.7",
    );
    let s = String::from_utf8(body).unwrap();
    assert!(s.contains("--BOUND123\r\nContent-Disposition: form-data; name=\"to_formats\"\r\n\r\nmd\r\n"));
    assert!(s.contains("name=\"files\"; filename=\"paper.pdf\""));
    assert!(s.contains("%PDF-1.7\r\n--BOUND123--\r\n"));

    let (md, warns) = parse_docling_response(
        r##"{"status":"success","document":{"md_content":"# Title\n\nBody"},"errors":[]}"##,
    )
    .unwrap();
    assert_eq!(md, "# Title\n\nBody");
    assert!(warns.is_empty());

    assert!(parse_docling_response(r#"{"status":"failure","errors":["corrupt pdf"]}"#).is_err());
    assert!(parse_docling_response(r#"{"status":"success","document":{}}"#).is_err());
}
