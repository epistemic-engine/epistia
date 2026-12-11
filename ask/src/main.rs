//! `epistia-ask` CLI — ask free-text questions (incl. negations, quantifiers, and
//! uniqueness checks) against any Epistia `.db` using its `<db>.yaml` sidecar.
//!
//! Usage:
//!   epistia-ask <db.sqlite> [--namespace NS] [--margin 0.25] [--narrate] "<question>"

use std::path::PathBuf;
use std::sync::Arc;

use epistia::Epistia;
use epistia_ask::{
    apply_plan_overrides, build_llm, execute_plan_with_opts, AskOpts, Asker, ExecuteOpts,
    LlmConfig, QueryPlan,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut db: Option<PathBuf> = None;
    let mut namespace: Option<String> = None;
    let mut profile: Option<String> = None;
    let mut margin: Option<f32> = None;
    let mut tag_threshold: Option<f32> = None;
    let mut as_of: Option<String> = None;
    let mut layers: Option<Vec<String>> = None;
    let mut plan_json: Option<String> = None;
    let mut narrate = false;
    let mut include_source_spans = false;
    let mut max_spans_per_item: Option<usize> = None;
    let mut question_parts: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--namespace" | "-n" => {
                i += 1;
                namespace = args.get(i).cloned();
            }
            "--profile" => {
                i += 1;
                profile = args.get(i).cloned();
            }
            "--margin" | "-m" => {
                i += 1;
                margin = args.get(i).and_then(|s| s.parse::<f32>().ok());
            }
            "--tag-threshold" => {
                i += 1;
                tag_threshold = args
                    .get(i)
                    .and_then(|s| s.parse::<f32>().ok())
                    .filter(|&f| (0.5..=0.99).contains(&f));
            }
            "--as-of" => {
                i += 1;
                as_of = args.get(i).cloned();
            }
            "--layers" => {
                i += 1;
                if let Some(raw) = args.get(i) {
                    let parsed: Vec<String> = raw
                        .split(',')
                        .map(|s| s.trim().to_ascii_lowercase())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if !parsed.is_empty() {
                        layers = Some(parsed);
                    }
                }
            }
            "--plan" => {
                i += 1;
                plan_json = args.get(i).cloned();
            }
            "--json" => {}
            "--narrate" => narrate = true,
            "--source-spans" => include_source_spans = true,
            "--max-spans-per-item" => {
                i += 1;
                max_spans_per_item = args.get(i).and_then(|s| s.parse::<usize>().ok());
            }
            "--help" | "-h" => {
                eprintln!(
                    "Usage: epistia-ask <db.sqlite> [--namespace NS] [--profile NAME] [--margin 0.20] [--tag-threshold 0.85] [--as-of YYYY-MM-DD] [--layers base,concepts] [--source-spans] [--max-spans-per-item N] [--narrate] [--plan '<JSON>'] [\"<question>\"]"
                );
                return Ok(());
            }
            other if db.is_none() && !other.starts_with('-') => {
                db = Some(PathBuf::from(other));
            }
            other => question_parts.push(other.to_string()),
        }
        i += 1;
    }

    let db = db.ok_or("missing <db.sqlite> argument")?;
    let mut builder = Epistia::builder().sqlite(&db);
    if let Some(ns) = namespace {
        builder = builder.namespace(ns);
    }
    if let Some(p) = &profile {
        builder = builder.profile(p);
    }
    let epistia = Arc::new(builder.build().await?);

    let result = if let Some(raw_plan) = plan_json {
        let mut plan: QueryPlan = serde_json::from_str(&raw_plan)
            .map_err(|e| format!("invalid --plan JSON: {e}"))?;
        apply_plan_overrides(&mut plan, tag_threshold, as_of);
        plan.set_layers_if_unset(layers);
        execute_plan_with_opts(
            &epistia,
            &plan,
            &ExecuteOpts {
                margin,
                include_source_spans,
                max_spans_per_item,
                ..Default::default()
            },
        )
        .await?
    } else {
        let question = question_parts.join(" ");
        if question.trim().is_empty() {
            return Err("missing <question> or --plan argument".into());
        }
        let (llm_cfg, fallback_cfg, cooldown) =
            LlmConfig::load_with_fallback(Some(&db), profile.as_deref());
        let llm = build_llm(llm_cfg, fallback_cfg, cooldown)?;
        let asker = Asker::new(epistia, Arc::from(llm));
        asker
            .ask(
                &question,
                AskOpts {
                    margin,
                    tag_threshold,
                    as_of,
                    layers,
                    narrate,
                    include_source_spans,
                    max_spans_per_item,
                    ..Default::default()
                },
            )
            .await?
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
