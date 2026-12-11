//! `epistia-convert` CLI — standalone document-to-Markdown converter for Epistia.
//!
//! Converts PDF / DOCX / PPTX / HTML / etc. into clean `.md` files (with SHA-256
//! skip-unchanged caching) so `epistia-ingest` stays 100% pure Markdown.

use std::path::PathBuf;

use epistia_convert::{
    convert_path, ConvertOpts, DoclingConfig, DoclingConverter, DEFAULT_DOCLING_TIMEOUT_SECS,
    DEFAULT_DOCLING_URL,
};

fn usage() -> ! {
    eprintln!(
        "epistia-convert <file|dir> [options]\n\
         \x20 --out DIR            output directory for .md files (default: alongside input files)\n\
         \x20 --backend NAME       converter backend (default: docling)\n\
         \x20 --docling-url URL    Docling Serve base URL (env: EPISTIA_DOCLING_URL, default: {DEFAULT_DOCLING_URL})\n\
         \x20 --ocr                enable OCR in Docling (default: off for native digital PDFs)\n\
         \x20 --no-tables          disable Docling table structure extraction\n\
         \x20 --timeout SECS       per-document HTTP timeout in seconds (default: {DEFAULT_DOCLING_TIMEOUT_SECS})\n\
         \x20 --concurrency N      bounded parallel conversions (default: 1)\n\
         \x20 --force              re-convert even if input SHA-256 matches cached .md\n\
         \x20 --quiet              suppress per-file progress lines"
    );
    std::process::exit(2);
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut input: Option<PathBuf> = None;
    let mut backend = "docling".to_string();
    let mut docling_cfg = DoclingConfig::default();
    let mut opts = ConvertOpts::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "-o" => {
                i += 1;
                opts.out_dir = Some(PathBuf::from(args.get(i).cloned().unwrap_or_else(|| usage())));
            }
            "--backend" => {
                i += 1;
                backend = args.get(i).cloned().unwrap_or_else(|| usage());
            }
            "--docling-url" => {
                i += 1;
                docling_cfg.base_url = args.get(i).cloned().unwrap_or_else(|| usage());
            }
            "--ocr" => docling_cfg.do_ocr = true,
            "--no-tables" => docling_cfg.do_table_structure = false,
            "--timeout" => {
                i += 1;
                docling_cfg.timeout_secs = args
                    .get(i)
                    .and_then(|s| s.parse::<u64>().ok())
                    .filter(|&n| n >= 10)
                    .unwrap_or_else(|| usage());
            }
            "--concurrency" | "-j" => {
                i += 1;
                opts.concurrency = args
                    .get(i)
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| n >= 1)
                    .unwrap_or_else(|| usage());
            }
            "--force" => opts.force = true,
            "--quiet" => opts.verbose = false,
            "--help" | "-h" => usage(),
            a if a.starts_with('-') => {
                eprintln!("unknown flag {a}");
                usage();
            }
            a => {
                if input.is_some() {
                    usage();
                }
                input = Some(PathBuf::from(a));
            }
        }
        i += 1;
    }

    let input = input.unwrap_or_else(|| usage());
    match backend.as_str() {
        "docling" => {
            let conv = DoclingConverter::new(docling_cfg)?;
            let rep = convert_path(&conv, &input, &opts).await?;
            println!(
                "converted {}/{} file(s) ({} skipped, {} failed, {} ms)",
                rep.files_converted,
                rep.files_total,
                rep.files_skipped,
                rep.files_failed,
                rep.duration_ms
            );
            if rep.files_failed > 0 {
                std::process::exit(1);
            }
        }
        other => {
            eprintln!("unknown backend '{other}' (supported: docling)");
            std::process::exit(2);
        }
    }
    Ok(())
}
