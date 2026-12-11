//! `epistia-ingest` CLI (v0.5) — Graph-Aware Incremental Markdown Ingestion.
//!
//! Accepts a single `.md` file OR a directory of `.md` files, builds the graph
//! incrementally (unit-by-unit and document-by-document) using the 3-track
//! existing-graph context selector, and respects full D46 sidecar/env config.

use std::path::PathBuf;

use epistia::{
    ClusterInduceOpts, Epistia, VariantLinkOpts, DEFAULT_CLUSTER_THRESHOLD, DEFAULT_TAG_THRESHOLD,
    DEFAULT_VARIANT_COSINE, DEFAULT_VARIANT_THRESHOLD,
};
use epistia_ingest::{
    build_community_summaries, build_llm, collect_markdown_files, detect_input_kind,
    evaluate_structured_nodes, ingest_document, ingest_structured, remember_note, update_document,
    verify_pending_with_concurrency, IngestOpts, InputKind, LlmConfig, RememberNoteOpts,
    StructuredEvalMode, StructuredIngestOpts, SummaryBuildOpts, DEFAULT_LLM_MODEL, DEFAULT_LLM_URL,
    DEFAULT_MAX_UNIT_CHARS, DEFAULT_RELATION_REUSE_THRESHOLD, DEFAULT_SEMANTIC_DEDUP_THRESHOLD,
    DEFAULT_SUMMARIES_LAYER,
};

fn usage() -> ! {
    eprintln!(
        "epistia-ingest <db> [<file.md|csv|tsv|json|xml|dir/>] [options]\n\
         \x20 --namespace NS               target namespace (default: from <db>.yaml or 'default')\n\
         \x20 --layer NAME                 target overlay layer for new nodes & edges (default: 'base')\n\
         \x20 --evaluate MODE              Layer-2 semantic eval for CSV/JSON/XML: none|dataset|auto (default: none)\n\
         \x20 --semantic-layer NAME        target overlay layer for --evaluate (default: 'knowledge')\n\
         \x20 --group-by COL               explicit grouping dimension column for CSV/tabular JSON\n\
         \x20 --max-graph-records N        max graph records/groups before AppStore table overflow (default: 250)\n\
         \x20 --note TEXT                  absorb a free-text memory note via graph-context extraction + dedup + P1/P4\n\
         \x20 --source-uri URI             provenance URI for --note (default: 'cli://memory/note')\n\
         \x20 --update                     incremental v1->v2 update by URI (diff sections, supersede removed/changed edges)\n\
         \x20 --profile NAME               select hybrid profile from <db>.yaml (e.g. cloud|local; env: EPISTIA_PROFILE)\n\
         \x20 --title T                    document title override (single file)\n\
         \x20 --max-unit-chars N           max chars per logical reading unit (default: {DEFAULT_MAX_UNIT_CHARS})\n\
         \x20 --no-semantic-chunking       disable embedding-guided semantic boundary splitting\n\
         \x20 --passes N                   extraction passes per unit (1=standard, 2=add gleaning pass; default: 1)\n\
         \x20 --concurrency N              bounded parallel units per wave after anchor unit 1 (default: 1)\n\
         \x20 --dedup-threshold F          semantic node dedup cosine threshold (0=disable; default: {DEFAULT_SEMANTIC_DEDUP_THRESHOLD:.2})\n\
         \x20 --relation-reuse-threshold F same-label semantic relation reuse cosine threshold (0=disable; default: {DEFAULT_RELATION_REUSE_THRESHOLD:.2})\n\
         \x20 --reference-date DATE        optional ISO-8601 document reference date for bi-temporal extraction\n\
         \x20 --language LANG              explicit extraction language override (e.g. en, nl, de, ja, or 'auto')\n\
         \x20 --force                      re-ingest even if source sha256 already exists in namespace\n\
         \x20 --llm-url URL                override OpenAI-compat LLM base URL\n\
         \x20 --llm-model M                override LLM model name\n\
         \x20 --llm-api-key K              override LLM API key (or use EPISTIA_LLM_API_KEY / <db>.yaml)\n\
         \x20 --entail                     run core P1 entailment (using DB default_margin) after ingest\n\
         \x20 --entail-concurrency N       bounded parallel batches during --entail / P4 (default: 1)\n\
         \x20 --check-contradictions       also run P4 contradiction checks during --entail\n\
         \x20 --link-variants              judge-verify variant_of / alias_of links (auto-runs with --entail unless --no-link-variants)\n\
         \x20 --no-link-variants           skip automatic variant_of / alias_of linking during --entail\n\
         \x20 --variant-threshold F        judge probability threshold for variant_of / alias_of (default: {DEFAULT_VARIANT_THRESHOLD:.2})\n\
         \x20 --variant-cosine F           min cosine similarity for structural variant candidates (default: {DEFAULT_VARIANT_COSINE:.2})\n\
         \x20 --tags                       run incremental core tag assignment for existing relation tags\n\
         \x20 --cluster-relations          bottom-up cluster untagged relations and induce/reuse tags\n\
         \x20 --cluster-threshold F        cosine threshold for --cluster-relations (default: {DEFAULT_CLUSTER_THRESHOLD:.2})\n\
         \x20 --tag-threshold F            judge probability threshold for tag assignment/induction (default: {DEFAULT_TAG_THRESHOLD:.2})\n\
         \x20 --measure                    run Manage measure gate\n\
         \x20 --build-summaries            run Hierarchical Louvain + Kev Faithfulness Gate to build/refresh '{DEFAULT_SUMMARIES_LAYER}'\n\
         \x20 --full-rebuild-summaries     wipe and rebuild all community summaries instead of incremental fingerprint reuse\n\
         \x20 --no-verify-summaries        skip build-time Kev P1 faithfulness gate when building summaries\n\
         \x20 --quiet                      suppress per-unit progress lines\n\
         LLM config: sidecar <db>.yaml `llm:` / env EPISTIA_LLM_* / flags; default {DEFAULT_LLM_URL}/{DEFAULT_LLM_MODEL}"
    );
    std::process::exit(2);
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut db: Option<PathBuf> = None;
    let mut target: Option<PathBuf> = None;
    let mut namespace: Option<String> = None;
    let mut profile: Option<String> = None;
    let mut title = String::new();
    let mut llm_url: Option<String> = None;
    let mut llm_model: Option<String> = None;
    let mut llm_api_key: Option<String> = None;
    let mut opts = IngestOpts::default();
    let mut note_text: Option<String> = None;
    let mut note_source_uri: Option<String> = None;
    let mut update_mode = false;
    let mut entail = false;
    let mut entail_concurrency: usize = 1;
    let mut check_contradictions = false;
    let mut link_variants = false;
    let mut no_link_variants = false;
    let mut variant_threshold = DEFAULT_VARIANT_THRESHOLD;
    let mut variant_cosine = DEFAULT_VARIANT_COSINE;
    let mut tags = false;
    let mut cluster_relations = false;
    let mut cluster_threshold = DEFAULT_CLUSTER_THRESHOLD;
    let mut tag_threshold: Option<f32> = None;
    let mut measure = false;
    let mut build_summaries = false;
    let mut full_rebuild_summaries = false;
    let mut no_verify_summaries = false;
    let mut eval_mode = StructuredEvalMode::None;
    let mut semantic_layer: Option<String> = None;
    let mut group_by_column: Option<String> = None;
    let mut max_graph_records: usize = 250;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--llm-url" => {
                i += 1;
                llm_url = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--llm-model" => {
                i += 1;
                llm_model = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--llm-api-key" => {
                i += 1;
                llm_api_key = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--namespace" | "-n" => {
                i += 1;
                namespace = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--layer" => {
                i += 1;
                opts.layer = args.get(i).cloned().unwrap_or_else(|| usage());
            }
            "--evaluate" => {
                i += 1;
                let raw = args.get(i).map(|s| s.to_ascii_lowercase()).unwrap_or_else(|| "auto".into());
                eval_mode = match raw.as_str() {
                    "none" | "off" => StructuredEvalMode::None,
                    "dataset" | "dataset_only" => StructuredEvalMode::DatasetOnly,
                    "auto" | "narrative" => StructuredEvalMode::Auto,
                    _ => usage(),
                };
            }
            "--semantic-layer" => {
                i += 1;
                semantic_layer = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--group-by" => {
                i += 1;
                group_by_column = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--max-graph-records" => {
                i += 1;
                max_graph_records = args
                    .get(i)
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| n >= 1)
                    .unwrap_or_else(|| usage());
            }
            "--note" => {
                i += 1;
                note_text = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--source-uri" => {
                i += 1;
                note_source_uri = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--update" => update_mode = true,
            "--profile" => {
                i += 1;
                profile = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--title" => {
                i += 1;
                title = args.get(i).cloned().unwrap_or_else(|| usage());
            }
            "--max-unit-chars" => {
                i += 1;
                opts.max_unit_chars = args
                    .get(i)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or_else(|| usage());
            }
            "--passes" => {
                i += 1;
                opts.passes = args
                    .get(i)
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| n >= 1)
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
            "--dedup-threshold" => {
                i += 1;
                let v = args
                    .get(i)
                    .and_then(|s| s.parse::<f32>().ok())
                    .filter(|&f| (0.0..=1.0).contains(&f))
                    .unwrap_or_else(|| usage());
                opts.semantic_dedup_threshold = if v <= 0.0 { None } else { Some(v) };
            }
            "--relation-reuse-threshold" => {
                i += 1;
                let v = args
                    .get(i)
                    .and_then(|s| s.parse::<f32>().ok())
                    .filter(|&f| (0.0..=1.0).contains(&f))
                    .unwrap_or_else(|| usage());
                opts.relation_reuse_threshold = if v <= 0.0 { None } else { Some(v) };
            }
            "--reference-date" => {
                i += 1;
                opts.reference_date = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--language" => {
                i += 1;
                opts.language = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--force" => opts.skip_unchanged = false,
            "--no-semantic-chunking" => opts.semantic_chunking = false,
            "--quiet" => opts.verbose = false,
            "--entail" => entail = true,
            "--entail-concurrency" => {
                i += 1;
                entail_concurrency = args
                    .get(i)
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| n >= 1)
                    .unwrap_or_else(|| usage());
            }
            "--check-contradictions" => {
                entail = true;
                check_contradictions = true;
            }
            "--link-variants" => link_variants = true,
            "--no-link-variants" => no_link_variants = true,
            "--variant-threshold" => {
                i += 1;
                variant_threshold = args
                    .get(i)
                    .and_then(|s| s.parse::<f32>().ok())
                    .filter(|&f| (0.5..=0.99).contains(&f))
                    .unwrap_or_else(|| usage());
            }
            "--variant-cosine" => {
                i += 1;
                variant_cosine = args
                    .get(i)
                    .and_then(|s| s.parse::<f32>().ok())
                    .filter(|&f| (0.0..=1.0).contains(&f))
                    .unwrap_or_else(|| usage());
            }
            "--tags" => tags = true,
            "--cluster-relations" => cluster_relations = true,
            "--cluster-threshold" => {
                i += 1;
                cluster_threshold = args
                    .get(i)
                    .and_then(|s| s.parse::<f32>().ok())
                    .filter(|&f| (0.3..=1.0).contains(&f))
                    .unwrap_or_else(|| usage());
            }
            "--tag-threshold" => {
                i += 1;
                tag_threshold = Some(
                    args.get(i)
                        .and_then(|s| s.parse::<f32>().ok())
                        .filter(|&f| (0.5..=0.99).contains(&f))
                        .unwrap_or_else(|| usage()),
                );
            }
            "--measure" => measure = true,
            "--build-summaries" => build_summaries = true,
            "--full-rebuild-summaries" => {
                build_summaries = true;
                full_rebuild_summaries = true;
            }
            "--no-verify-summaries" => no_verify_summaries = true,
            "--help" | "-h" => usage(),
            a if a.starts_with('-') => {
                eprintln!("unknown flag {a}");
                usage();
            }
            a => {
                if db.is_none() {
                    db = Some(PathBuf::from(a));
                } else if target.is_none() {
                    target = Some(PathBuf::from(a));
                } else {
                    usage();
                }
            }
        }
        i += 1;
    }

    let db = db.unwrap_or_else(|| usage());
    if target.is_none()
        && note_text.is_none()
        && !entail
        && !link_variants
        && !tags
        && !cluster_relations
        && !measure
        && !build_summaries
    {
        usage();
    }

    // D46-compliant open: merges process config < <db>.yaml sidecar < env < CLI namespace,
    // preserving default_margin, max_state_bytes, and cached judge_caps.
    let mut builder = Epistia::builder().sqlite(&db);
    if let Some(ns) = &namespace {
        builder = builder.namespace(ns);
    }
    if let Some(p) = &profile {
        builder = builder.profile(p);
    }
    let epistia = builder.build().await?;

    let had_target = target.is_some();
    let mut entailed_per_doc = false;
    let mut newly_proposed_edges: Vec<String> = Vec::new();
    let mut newly_touched_nodes: Vec<String> = Vec::new();

    if let Some(ref text) = note_text {
        let (mut llm_cfg, fallback_llm_cfg, fallback_cooldown) =
            LlmConfig::load_with_fallback(&db, profile.as_deref());
        if let Some(u) = llm_url.as_ref() {
            llm_cfg.base_url = u.clone();
        }
        if let Some(m) = llm_model.as_ref() {
            llm_cfg.model = m.clone();
        }
        if let Some(k) = llm_api_key.as_ref() {
            llm_cfg.api_key = Some(k.clone());
        }
        let llm = build_llm(llm_cfg, fallback_llm_cfg, fallback_cooldown)?;
        let nopts = RememberNoteOpts {
            source_uri: note_source_uri
                .clone()
                .unwrap_or_else(|| "cli://memory/note".to_string()),
            reference_date: opts.reference_date.clone(),
            layer: opts.layer.clone(),
            verify: true,
            link_variants: !no_link_variants,
            semantic_dedup: opts.semantic_dedup_threshold.is_some(),
            dedup_threshold: opts
                .semantic_dedup_threshold
                .unwrap_or(DEFAULT_SEMANTIC_DEDUP_THRESHOLD),
            kev_borderline_dedup: true,
        };
        let rep = remember_note(&epistia, llm.as_ref(), text, &nopts).await?;
        println!("{}", serde_json::to_string_pretty(&rep)?);
    }

    if let Some(path) = target {
        let (mut llm_cfg, fallback_llm_cfg, fallback_cooldown) =
            LlmConfig::load_with_fallback(&db, profile.as_deref());
        if let Some(u) = llm_url.as_ref() {
            llm_cfg.base_url = u.clone();
        }
        if let Some(m) = llm_model.as_ref() {
            llm_cfg.model = m.clone();
        }
        if let Some(k) = llm_api_key.as_ref() {
            llm_cfg.api_key = Some(k.clone());
        }
        let llm = build_llm(llm_cfg.clone(), fallback_llm_cfg, fallback_cooldown)?;

        if path.is_dir() {
            println!(
                "ingesting directory {:?} (ns={}, llm={} @ {}) into {:?}",
                path,
                epistia.namespace(),
                llm_cfg.model,
                llm_cfg.base_url,
                db
            );
            let files = collect_markdown_files(&path)?;
            for file in files {
                let markdown = std::fs::read_to_string(&file)?;
                let doc_title = file
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "doc".into());
                let uri = file
                    .canonicalize()
                    .map(|p| format!("file://{}", p.display()))
                    .unwrap_or_else(|_| file.display().to_string());
                let rep = if update_mode {
                    update_document(&epistia, llm.as_ref(), &uri, &doc_title, &markdown, &opts).await?
                } else {
                    ingest_document(&epistia, llm.as_ref(), &uri, &doc_title, &markdown, &opts).await?
                };
                if rep.skipped_unchanged {
                    println!("  SKIP (unchanged): {}", rep.uri);
                } else {
                    let upd_note = if rep.updated_from_source_id.is_some() {
                        format!(
                            " [update: {} unchanged units skipped, {} superseded, {} recomputed]",
                            rep.units_skipped_unchanged, rep.edges_superseded, rep.edges_recomputed
                        )
                    } else {
                        String::new()
                    };
                    let dedup_note = if rep.cross_doc_merges_approved > 0
                        || rep.cross_doc_merges_rejected > 0
                        || rep.edges_self_loop_skipped > 0
                    {
                        format!(
                            " [cross-doc dedup: +{} merged / {} separated; {} self-loops skipped]",
                            rep.cross_doc_merges_approved,
                            rep.cross_doc_merges_rejected,
                            rep.edges_self_loop_skipped,
                        )
                    } else {
                        String::new()
                    };
                    println!(
                        "  OK {}: units {}/{}, +{} nodes ({} reused, {} sem-merged), +{} rels ({} reused), +{} edges ({} corroborated, {} syn-corrob, {} deduped, {} dropped), {} mentions ({} ms){}{}",
                        rep.uri,
                        rep.units_succeeded,
                        rep.units_total,
                        rep.nodes_created,
                        rep.nodes_reused,
                        rep.nodes_semantically_merged,
                        rep.relations_created,
                        rep.relations_reused,
                        rep.edges_proposed,
                        rep.edges_corroborated,
                        rep.edges_synonym_corroborated,
                        rep.edges_deduped,
                        rep.edges_dropped,
                        rep.mentions_recorded,
                        rep.duration_ms,
                        upd_note,
                        dedup_note,
                    );
                    newly_touched_nodes.extend(rep.touched_node_ids.iter().cloned());
                    let mut to_verify = rep.proposed_edge_ids.clone();
                    for cid in &rep.corroborated_edge_ids {
                        if !to_verify.contains(cid) {
                            to_verify.push(cid.clone());
                        }
                    }
                    if entail && !to_verify.is_empty() {
                        // Per-document entailment keeps P1 source-span states focused on this
                        // document and lets subsequent documents see confirmed edges immediately.
                        let vr = verify_pending_with_concurrency(
                            &epistia,
                            Some(&to_verify),
                            check_contradictions,
                            entail_concurrency,
                        )
                        .await?;
                        println!(
                            "    entailment (margin {:.2}, concurrency={}, {} ms): {} confirmed, {} rejected, {} proposed-flagged (contradictions: {}/{})",
                            vr.margin_used,
                            entail_concurrency,
                            vr.duration_ms,
                            vr.confirmed,
                            vr.rejected,
                            vr.proposed_flagged,
                            vr.contradictions_recorded,
                            vr.contradictions_checked,
                        );
                    } else {
                        newly_proposed_edges.extend(to_verify);
                    }
                }
            }
            if entail {
                entailed_per_doc = true;
            }
        } else {
            let raw_bytes = std::fs::read(&path)?;
            let fname = path.file_name().map(|s| s.to_string_lossy().to_string());
            if title.is_empty() {
                title = path
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "doc".into());
            }
            let uri = path
                .canonicalize()
                .map(|p| format!("file://{}", p.display()))
                .unwrap_or_else(|_| path.display().to_string());

            if let InputKind::Structured { format } =
                detect_input_kind(fname.as_deref(), &raw_bytes)
            {
                let payload = String::from_utf8(raw_bytes)
                    .map_err(|e| format!("structured file must be valid UTF-8: {e}"))?;
                let sopts = StructuredIngestOpts {
                    source_uri: uri.clone(),
                    title: Some(title.clone()),
                    layer: opts.layer.clone(),
                    max_graph_records,
                    group_by_column: group_by_column.clone(),
                    eval_mode,
                    semantic_layer: semantic_layer.clone(),
                    reference_date: opts.reference_date.clone(),
                    entail,
                    ..StructuredIngestOpts::default()
                };
                let srep = ingest_structured(&epistia, &payload, format, &sopts).await?;
                println!(
                    "structured {:?} ({}): unchanged={}, +{} nodes ({} updated, {} reused), +{} edges ({} superseded), rows={}, grouped_by={:?}, app_table={}, footnotes={}",
                    srep.format,
                    srep.content_class,
                    srep.unchanged,
                    srep.nodes_created,
                    srep.nodes_updated,
                    srep.nodes_reused,
                    srep.edges_created,
                    srep.edges_superseded,
                    srep.row_count,
                    srep.grouped_by,
                    srep.stored_in_app_table,
                    srep.footnotes.len(),
                );
                if eval_mode != StructuredEvalMode::None && !srep.root_node_id.is_empty() {
                    let erep =
                        evaluate_structured_nodes(&epistia, llm.as_ref(), &srep.root_node_id, &sopts)
                            .await?;
                    println!(
                        "  layer-2 eval ({}, layer={}): llm_calls={}, triage_calls={}, narrative={}/{} (skipped={}), claims={}, concept_links={}, verified={}",
                        erep.mode,
                        erep.semantic_layer,
                        erep.llm_calls,
                        erep.judge_triage_calls,
                        erep.narrative_nodes_evaluated,
                        erep.narrative_nodes_total,
                        erep.narrative_nodes_skipped_by_triage,
                        erep.claims_created,
                        erep.concept_links_created,
                        erep.edges_verified,
                    );
                }
            } else {
                let markdown = String::from_utf8(raw_bytes)
                    .map_err(|e| format!("document file must be valid UTF-8: {e}"))?;
                println!(
                    "ingesting {} (ns={}, llm={} @ {}) into {:?}",
                    title,
                    epistia.namespace(),
                    llm_cfg.model,
                    llm_cfg.base_url,
                    db
                );
                let rep = if update_mode {
                    update_document(&epistia, llm.as_ref(), &uri, &title, &markdown, &opts).await?
                } else {
                    ingest_document(&epistia, llm.as_ref(), &uri, &title, &markdown, &opts).await?
                };
                if rep.skipped_unchanged {
                    println!("skipped unchanged document (source {})", rep.source_id);
                } else {
                    let upd_note = if rep.updated_from_source_id.is_some() {
                        format!(
                            " [update: {} unchanged units skipped, {} superseded, {} recomputed]",
                            rep.units_skipped_unchanged, rep.edges_superseded, rep.edges_recomputed
                        )
                    } else {
                        String::new()
                    };
                    let dedup_note = if rep.cross_doc_merges_approved > 0
                        || rep.cross_doc_merges_rejected > 0
                        || rep.edges_self_loop_skipped > 0
                    {
                        format!(
                            " [cross-doc dedup: +{} merged / {} separated; {} self-loops skipped]",
                            rep.cross_doc_merges_approved,
                            rep.cross_doc_merges_rejected,
                            rep.edges_self_loop_skipped,
                        )
                    } else {
                        String::new()
                    };
                    println!(
                        "units {}/{}: +{} nodes ({} reused, {} sem-merged), +{} rels ({} reused), +{} edges ({} corroborated, {} syn-corrob, {} deduped, {} dropped), {} mentions (source {}, {} ms){}{}",
                        rep.units_succeeded,
                        rep.units_total,
                        rep.nodes_created,
                        rep.nodes_reused,
                        rep.nodes_semantically_merged,
                        rep.relations_created,
                        rep.relations_reused,
                        rep.edges_proposed,
                        rep.edges_corroborated,
                        rep.edges_synonym_corroborated,
                        rep.edges_deduped,
                        rep.edges_dropped,
                        rep.mentions_recorded,
                        rep.source_id,
                        rep.duration_ms,
                        upd_note,
                        dedup_note,
                    );
                    newly_proposed_edges.extend(rep.proposed_edge_ids);
                    newly_proposed_edges.extend(rep.corroborated_edge_ids);
                    newly_touched_nodes.extend(rep.touched_node_ids);
                }
            }
        }
    }

    if entail && !entailed_per_doc {
        let sel = if newly_proposed_edges.is_empty() {
            None
        } else {
            Some(newly_proposed_edges.as_slice())
        };
        let vr = verify_pending_with_concurrency(
            &epistia,
            sel,
            check_contradictions,
            entail_concurrency,
        )
        .await?;
        println!(
            "entailment (margin {:.2}, concurrency={}, {} ms): {} confirmed, {} rejected, {} proposed-flagged (contradictions: {}/{})",
            vr.margin_used,
            entail_concurrency,
            vr.duration_ms,
            vr.confirmed,
            vr.rejected,
            vr.proposed_flagged,
            vr.contradictions_recorded,
            vr.contradictions_checked,
        );
    }

    let run_variant_linker = link_variants || (entail && had_target && !no_link_variants);
    if run_variant_linker {
        let focus = if had_target && !newly_touched_nodes.is_empty() {
            Some(newly_touched_nodes)
        } else {
            None
        };
        let lr = epistia
            .link_entity_variants(&VariantLinkOpts {
                threshold: variant_threshold,
                cosine_threshold: variant_cosine,
                focus_node_ids: focus,
                ..Default::default()
            })
            .await?;
        if lr.skipped_no_judge {
            println!("variant linking: skipped (no judge configured)");
        } else {
            println!(
                "variant linking (p>={:.2}, cos>={:.2}, {} ms): scanned {} topics, {} candidates ({} judged) -> +{} variant_of, +{} alias_of, {} rejected",
                variant_threshold,
                variant_cosine,
                lr.duration_ms,
                lr.nodes_scanned,
                lr.candidates_found,
                lr.candidates_judged,
                lr.variant_links_created,
                lr.alias_links_created,
                lr.rejected_by_judge,
            );
            for rec in lr.links.iter().filter(|r| r.created) {
                let cos = rec
                    .cosine
                    .map(|v| format!(", cos={v:.2}"))
                    .unwrap_or_default();
                println!(
                    "  {} --[{}]--> {} (p={:.2}{})",
                    rec.specific_label, rec.verdict, rec.base_label, rec.probability, cos
                );
            }
        }
    }

    if tags {
        let n = epistia.assign_all_tags(tag_threshold).await?;
        println!("tag assignment (core incremental): {n} newly assigned");
    }
    if cluster_relations {
        let cr = epistia
            .cluster_and_induce_relations(&ClusterInduceOpts {
                cluster_threshold,
                tag_threshold,
                ..Default::default()
            })
            .await?;
        println!(
            "relation clustering (sim>={:.2}, tag>={:.2}): scanned {} untagged, {} clusters found ({} examined) -> +{} induced, {} reused, {} assignments",
            cluster_threshold,
            tag_threshold.unwrap_or_else(|| epistia.default_tag_threshold()),
            cr.untagged_relations_scanned,
            cr.clusters_found,
            cr.clusters_examined,
            cr.tags_induced,
            cr.tags_reused,
            cr.relations_assigned,
        );
        for s in &cr.summaries {
            println!(
                "  tag '{}' ({}{}) <- {:?} ({} matched rels)",
                s.tag_label,
                if s.induced { "induced" } else { "reused" },
                if s.query_flipped { ", flipped" } else { "" },
                s.cluster_labels,
                s.matched_relations,
            );
        }
    }
    if build_summaries {
        let (mut llm_cfg, fallback_llm_cfg, fallback_cooldown) =
            LlmConfig::load_with_fallback(&db, profile.as_deref());
        if let Some(u) = llm_url.as_ref() {
            llm_cfg.base_url = u.clone();
        }
        if let Some(m) = llm_model.as_ref() {
            llm_cfg.model = m.clone();
        }
        if let Some(k) = llm_api_key.as_ref() {
            llm_cfg.api_key = Some(k.clone());
        }
        let llm = build_llm(llm_cfg, fallback_llm_cfg, fallback_cooldown).ok();
        let sum_opts = SummaryBuildOpts {
            source_layers: vec![opts.layer.clone()],
            incremental: !full_rebuild_summaries,
            verify_faithfulness: !no_verify_summaries,
            concurrency: (opts.concurrency > 1).then_some(opts.concurrency),
            ..Default::default()
        };
        let sr = build_community_summaries(&epistia, llm.as_deref(), &sum_opts).await?;
        println!(
            "summaries layer '{}' (from {:?}, Q={:.3}, {}x conc, {} ms): {} L0 / {} L1 detected -> +{} built ({} L1, {} L0), {} reused, {} cleared, {} Kev checks ({} pruned, avg faith={})",
            sr.target_layer,
            sr.source_layers,
            sr.modularity,
            sr.concurrency_used,
            sr.duration_ms,
            sr.communities_detected,
            sr.macro_communities_detected,
            sr.summaries_created,
            sr.level1_created,
            sr.level0_created,
            sr.summaries_reused,
            sr.previous_nodes_deleted,
            sr.kev_checks,
            sr.sentences_pruned,
            sr.avg_faithfulness_p.map(|f| format!("{f:.3}")).unwrap_or_else(|| "n/a".into()),
        );
        for entry in &sr.summaries {
            println!(
                "  [L{} #{} · {} members{}] {}: {}",
                entry.level,
                entry.community_id,
                entry.member_count,
                entry.faithfulness_p.map(|f| format!(" · faith={f:.2}")).unwrap_or_default(),
                entry.title,
                entry.summary
            );
        }
    }
    if measure {
        let ev =
            epistia_manage::measure::measure(&db, &epistia_manage::measure::default_queries())
                .await?;
        println!(
            "measure: MRR full={:.2} scoped={:.2} | {}",
            ev.mrr_full, ev.mrr_scoped, ev.recommendation
        );
    }
    Ok(())
}
