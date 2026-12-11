//! epistia-manage CLI (P1: report). Modes check/propose/apply arrive P2/P4.

use std::path::PathBuf;

fn usage() -> ! {
    eprintln!(
        "epistia-manage <db> [--mode report|assign|cluster-induce|induce|check|link-variants|maintain|measure] [options]\n\
         \x20 report          (P1) fork clusters + coverage + usage, zero model calls\n\
         \x20 assign          (P2) incremental core tag assignment for existing relation tags\n\
         \x20 cluster-induce  (P2) bottom-up cosine clustering -> induce/reuse core relation tags\n\
         \x20 induce          (P2) manually induce a relation label (--label L --body B [--directional])\n\
         \x20 check           (P2) tag integrity verification against relation_inverse\n\
         \x20 link-variants   (P2) judge-verify variant_of / alias_of links between existing topic entities\n\
         \x20 maintain        (P2) full maintenance cycle: assign + link-variants + check\n\
         \x20 measure         (P3) retrieval recall@k / MRR evaluation\n\
         Options:\n\
         \x20 --namespace NS          target namespace (default: primary namespace in DB)\n\
         \x20 --profile NAME          select hybrid profile from <db>.yaml (e.g. cloud|local; env: EPISTIA_PROFILE)\n\
         \x20 --threshold F           cosine cluster threshold for report/cluster-induce (default: 0.85)\n\
         \x20 --tag-threshold F       judge probability threshold for tag assignment/induction\n\
         \x20 --variant-threshold F   judge probability threshold for link-variants (default: 0.85)\n\
         \x20 --variant-cosine F      min cosine similarity for structural variant candidates (default: 0.65)\n\
         \x20 --dry-run               preview link-variants decisions without writing edges"
    );
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut db: Option<PathBuf> = None;
    let mut mode = "report".to_string();
    let mut opts = epistia_manage::ReportOpts::default();
    let mut profile: Option<String> = None;
    let mut tag_threshold: Option<f32> = None;
    let mut variant_threshold = epistia::DEFAULT_VARIANT_THRESHOLD;
    let mut variant_cosine = epistia::DEFAULT_VARIANT_COSINE;
    let mut dry_run = false;
    let mut label = String::new();
    let mut body = String::new();
    let mut directional = false;
    let mut queries_file: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => { i += 1; mode = args.get(i).cloned().unwrap_or_else(|| usage()); }
            "--threshold" => { i += 1; opts.threshold = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()); }
            "--tag-threshold" => { i += 1; tag_threshold = Some(args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage())); }
            "--variant-threshold" => { i += 1; variant_threshold = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()); }
            "--variant-cosine" => { i += 1; variant_cosine = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()); }
            "--dry-run" => { dry_run = true; }
            "--namespace" => { i += 1; opts.namespace = Some(args.get(i).cloned().unwrap_or_else(|| usage())); }
            "--profile" => { i += 1; profile = Some(args.get(i).cloned().unwrap_or_else(|| usage())); }
            "--label" => { i += 1; label = args.get(i).cloned().unwrap_or_else(|| usage()); }
            "--body" => { i += 1; body = args.get(i).cloned().unwrap_or_else(|| usage()); }
            "--directional" => { directional = true; }
            "--queries" => { i += 1; queries_file = Some(args.get(i).cloned().unwrap_or_else(|| usage())); }
            "--help" | "-h" => usage(),
            a if a.starts_with('-') => { eprintln!("unknown flag {a}"); usage(); }
            a => { if db.is_some() { usage(); } db = Some(PathBuf::from(a)); }
        }
        i += 1;
    }
    let db = db.unwrap_or_else(|| usage());
    match mode.as_str() {
        "report" => match epistia_manage::report(&db, &opts) {
            Ok(r) => {
                println!("run {} @ {} (threshold {})", r.run_id, r.generated_at, r.threshold);
                println!("coverage: {}/{} nodes tagged ({:.1}%), {} unassigned",
                    r.coverage.tagged_nodes, r.coverage.total_nodes, r.coverage.coverage_pct, r.coverage.unassigned_nodes);
                println!("usage total: {}", r.usage_total);
                println!("clusters ({}):", r.clusters.len());
                for c in &r.clusters {
                    let labels: Vec<&str> = c.members.iter().map(|m| m.label.as_str()).collect();
                    println!("  [min_sim {:.3}] {}", c.min_sim, labels.join(" / "));
                }
                println!("top usage:");
                for u in &r.usage_top {
                    println!("  {} ({}): use={} recall={} traversal={} judge={}", u.label, u.id, u.use_count, u.recall_hits, u.traversal_visits, u.judge_inclusions);
                }
            }
            Err(e) => { eprintln!("report error: {e}"); std::process::exit(1); }
        },
        "assign" => {
            let rt = tokio::runtime::Runtime::new().unwrap();
            match rt.block_on(epistia_manage::tags::assign(&db)) {
                Ok(n) => println!("assigned {n} tag(s) (near-line, judge-gated)"),
                Err(e) => { eprintln!("assign error: {e}"); std::process::exit(1); }
            }
        }
        "cluster-induce" => {
            let rt = tokio::runtime::Runtime::new().unwrap();
            let res: Result<epistia::ClusterInduceReport, String> = rt.block_on(async {
                let mut b = epistia::Epistia::builder().sqlite(&db);
                if let Some(ns) = &opts.namespace {
                    b = b.namespace(ns);
                } else if let Some(ns) = epistia_manage::tags::primary_namespace(&db) {
                    b = b.namespace(ns);
                }
                if let Some(p) = &profile {
                    b = b.profile(p);
                }
                let c = b.build().await.map_err(|e| e.to_string())?;
                c.cluster_and_induce_relations(&epistia::ClusterInduceOpts {
                    cluster_threshold: opts.threshold,
                    tag_threshold,
                    ..Default::default()
                })
                .await
                .map_err(|e| e.to_string())
            });
            match res {
                Ok(cr) => {
                    println!(
                        "cluster-induce (sim>={:.2}): scanned {} untagged, {} clusters ({} examined) -> +{} induced, {} reused, {} assignments",
                        opts.threshold, cr.untagged_relations_scanned, cr.clusters_found,
                        cr.clusters_examined, cr.tags_induced, cr.tags_reused, cr.relations_assigned
                    );
                    for s in &cr.summaries {
                        println!(
                            "  tag '{}' ({}{}) <- {:?} ({} matched rels)",
                            s.tag_label,
                            if s.induced { "induced" } else { "reused" },
                            if s.query_flipped { ", flipped" } else { "" },
                            s.cluster_labels,
                            s.matched_relations
                        );
                    }
                }
                Err(e) => { eprintln!("cluster-induce error: {e}"); std::process::exit(1); }
            }
        }
        "check" => {
            let rt = tokio::runtime::Runtime::new().unwrap();
            match rt.block_on(epistia_manage::tags::check_integrity(&db)) {
                Ok(m) => { println!("integrity mismatches: {}", m.len()); for x in m { println!("  {x}"); } }
                Err(e) => { eprintln!("check error: {e}"); std::process::exit(1); }
            }
        }
        "link-variants" => {
            let rt = tokio::runtime::Runtime::new().unwrap();
            let res: Result<epistia::VariantLinkReport, String> = rt.block_on(async {
                let mut b = epistia::Epistia::builder().sqlite(&db);
                if let Some(ns) = &opts.namespace {
                    b = b.namespace(ns);
                } else if let Some(ns) = epistia_manage::tags::primary_namespace(&db) {
                    b = b.namespace(ns);
                }
                if let Some(p) = &profile {
                    b = b.profile(p);
                }
                let c = b.build().await.map_err(|e| e.to_string())?;
                c.link_entity_variants(&epistia::VariantLinkOpts {
                    threshold: variant_threshold,
                    cosine_threshold: variant_cosine,
                    dry_run,
                    ..Default::default()
                })
                .await
                .map_err(|e| e.to_string())
            });
            match res {
                Ok(lr) => {
                    if lr.skipped_no_judge {
                        println!("link-variants: skipped (no judge configured)");
                    } else {
                        println!(
                            "link-variants{dry} (p>={:.2}, cos>={:.2}, {} ms): scanned {} topics, {} candidates ({} judged) -> +{} variant_of, +{} alias_of, {} rejected",
                            variant_threshold,
                            variant_cosine,
                            lr.duration_ms,
                            lr.nodes_scanned,
                            lr.candidates_found,
                            lr.candidates_judged,
                            lr.variant_links_created,
                            lr.alias_links_created,
                            lr.rejected_by_judge,
                            dry = if lr.dry_run { " [DRY-RUN]" } else { "" },
                        );
                        for rec in &lr.links {
                            let tag = if rec.created {
                                "LINKED"
                            } else if lr.dry_run && matches!(rec.verdict.as_str(), "variant_of" | "alias_of") && rec.probability >= variant_threshold {
                                "WOULD_LINK"
                            } else {
                                "SKIP"
                            };
                            let cos = rec.cosine.map(|v| format!(", cos={v:.2}")).unwrap_or_default();
                            println!(
                                "  [{tag:10}] {} --[{}]--> {} (p={:.2}, margin={:.2}{cos}, {})",
                                rec.specific_label, rec.verdict, rec.base_label, rec.probability, rec.margin, rec.prefilter_reason
                            );
                        }
                    }
                }
                Err(e) => { eprintln!("link-variants error: {e}"); std::process::exit(1); }
            }
        }
        "maintain" => {
            let rt = tokio::runtime::Runtime::new().unwrap();
            match rt.block_on(epistia_manage::tags::assign(&db)) {
                Ok(n) => println!("[1/3 assign] assigned {n} tag(s)"),
                Err(e) => { eprintln!("maintain assign error: {e}"); std::process::exit(1); }
            }
            let lr_res: Result<epistia::VariantLinkReport, String> = rt.block_on(async {
                let mut b = epistia::Epistia::builder().sqlite(&db);
                if let Some(ns) = &opts.namespace {
                    b = b.namespace(ns);
                } else if let Some(ns) = epistia_manage::tags::primary_namespace(&db) {
                    b = b.namespace(ns);
                }
                if let Some(p) = &profile {
                    b = b.profile(p);
                }
                let c = b.build().await.map_err(|e| e.to_string())?;
                c.link_entity_variants(&epistia::VariantLinkOpts {
                    threshold: variant_threshold,
                    cosine_threshold: variant_cosine,
                    dry_run,
                    ..Default::default()
                })
                .await
                .map_err(|e| e.to_string())
            });
            match lr_res {
                Ok(lr) => println!(
                    "[2/3 link-variants] scanned {} topics, {} candidates -> +{} variant_of, +{} alias_of, {} rejected ({} ms)",
                    lr.nodes_scanned, lr.candidates_found, lr.variant_links_created, lr.alias_links_created, lr.rejected_by_judge, lr.duration_ms
                ),
                Err(e) => { eprintln!("maintain link-variants error: {e}"); std::process::exit(1); }
            }
            match rt.block_on(epistia_manage::tags::check_integrity(&db)) {
                Ok(m) => {
                    println!("[3/3 check] integrity mismatches: {}", m.len());
                    for x in m { println!("  {x}"); }
                }
                Err(e) => { eprintln!("maintain check error: {e}"); std::process::exit(1); }
            }
        }
        "induce" => {
            if label.is_empty() { usage(); }
            let rt = tokio::runtime::Runtime::new().unwrap();
            match rt.block_on(epistia_manage::tags::induce_label(&db, &label, &body, directional)) {
                Ok(id) => println!("induced label {id} ({label}) directional={directional}"),
                Err(e) => { eprintln!("induce error: {e}"); std::process::exit(1); }
            }
        }
        "measure" => {
            let rt = tokio::runtime::Runtime::new().unwrap();
            let queries: Vec<epistia_manage::measure::QuerySpec> = match &queries_file {
                Some(f) => serde_json::from_str(&std::fs::read_to_string(f).unwrap()).unwrap(),
                None => epistia_manage::measure::default_queries(),
            };
            match rt.block_on(epistia_manage::measure::measure(&db, &queries)) {
                Ok(ev) => {
                    println!("recall@1 full={:.2} scoped={:.2} | recall@3 full={:.2} scoped={:.2} | MRR full={:.2} scoped={:.2}", ev.recall_at_1_full, ev.recall_at_1_scoped, ev.recall_at_3_full, ev.recall_at_3_scoped, ev.mrr_full, ev.mrr_scoped);
                    println!("coverage={:.1}% usage_concentration={:.2} nodes={} scale={}", ev.coverage_pct, ev.usage_concentration, ev.node_count, ev.q5_scale);
                    for r in &ev.results { println!("  {:32} full={:?} scoped={:?} (scoped_set={})", r.query, r.rank_full, r.rank_scoped, r.scoped_size); }
                    println!("RECOMMENDATION: {}", ev.recommendation);
                }
                Err(e) => { eprintln!("measure error: {e}"); std::process::exit(1); }
            }
        }
        m => { eprintln!("mode '{m}' unknown; P1 report, P2 assign/check/induce, P3 measure, P4 propose/apply"); std::process::exit(2); }
    }
}
