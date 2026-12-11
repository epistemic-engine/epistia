//! P3: measure recall/reason quality WITH vs WITHOUT tag scoping on a real
//! graph; coverage + usage-concentration (feedback monitor) + Q5 scale;
//! evidence report + go/no-go for P4–P6. Writes only the overlay ledger.

use std::collections::HashSet;
use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuerySpec {
    pub query: String,
    pub expected: String,
    pub tag: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryResult {
    pub query: String,
    pub expected: String,
    pub tag: String,
    pub rank_full: Option<usize>,
    pub rank_scoped: Option<usize>,
    pub scoped_size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Evidence {
    pub run_id: String,
    pub generated_at: String,
    pub results: Vec<QueryResult>,
    pub recall_at_1_full: f32,
    pub recall_at_1_scoped: f32,
    pub recall_at_3_full: f32,
    pub recall_at_3_scoped: f32,
    pub mrr_full: f32,
    pub mrr_scoped: f32,
    pub coverage_pct: f32,
    pub usage_concentration: f32,
    pub node_count: i64,
    pub q5_scale: String,
    pub recommendation: String,
}

pub fn default_queries() -> Vec<QuerySpec> {
    vec![
        QuerySpec { query: "where is the relational database".into(), expected: "mimir".into(), tag: "infrastructure".into() },
        QuerySpec { query: "source code hosting".into(), expected: "muninn".into(), tag: "hosting".into() },
        QuerySpec { query: "wiki server".into(), expected: "saga".into(), tag: "infrastructure".into() },
        QuerySpec { query: "directory services".into(), expected: "heimdal".into(), tag: "infrastructure".into() },
        QuerySpec { query: "document processing".into(), expected: "docling".into(), tag: "infrastructure".into() },
    ]
}

fn rank_of(hits: &[epistia::Hit], expected: &str) -> Option<usize> {
    hits.iter().position(|h| h.id == expected).map(|i| i + 1)
}

fn metrics(ranks: &[Option<usize>]) -> (f32, f32, f32) {
    let n = ranks.len() as f32;
    if n == 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let r1 = ranks.iter().filter(|r| **r == Some(1)).count() as f32 / n;
    let r3 = ranks.iter().filter(|r| matches!(r, Some(1..=3))).count() as f32 / n;
    let mrr = ranks.iter().filter_map(|r| r.map(|x| 1.0 / x as f32)).sum::<f32>() / n;
    (r1, r3, mrr)
}

pub async fn measure(core: &Path, queries: &[QuerySpec]) -> Result<Evidence, String> {
    let cfg = epistia::Config::sidecar_for(core).map_err(|e| e.to_string())?.unwrap_or_default();
    let mut b = epistia::Epistia::builder().sqlite(core);
    if let Some(ns) = crate::tags::primary_namespace(core) {
        b = b.namespace(ns);
    }
    if let Some(e) = cfg.build_embedder().map_err(|e| e.to_string())? {
        b = b.embedder(e);
    }
    let c = b.build().await.map_err(|e| e.to_string())?;
    let tags = crate::tags::list_tags(core).await?;
    let mut results = Vec::new();
    for q in queries {
        let opts = if c.embedder().is_some() {
            epistia::RecallOpts::hybrid(25)
        } else {
            epistia::RecallOpts::text_only(25)
        };
        let hits = c
            .recall(&q.query, opts)
            .await
            .map_err(|e| e.to_string())?;
        let rank_full = rank_of(&hits, &q.expected);
        // scoped candidate set: members of the query's tag + endpoints of edges
        // whose relation carries that tag (1-hop), so entities are included
        let tag_id = tags.iter().find(|t| t.label == q.tag).map(|t| t.id.clone());
        let (rank_scoped, scoped_size) = match tag_id {
            Some(tid) => {
                let members = crate::tags::tag_members(core, &tid).map_err(|e| e.to_string())?;
                if members.is_empty() {
                    // no assignments yet → scoping not applied → neutral
                    (rank_full, hits.len())
                } else {
                let rel_ids: Vec<String> = members.iter().map(|m| m.node_id.clone()).collect();
                let mut set: HashSet<String> = rel_ids.iter().cloned().collect();
                for (s, d) in c.store().edge_endpoints_for_relations(&rel_ids).await.unwrap_or_default() {
                    set.insert(s);
                    set.insert(d);
                }
                let scoped: Vec<epistia::Hit> = hits.iter().filter(|h| set.contains(&h.id)).cloned().collect();
                (rank_of(&scoped, &q.expected), set.len())
                }
            }
            None => (rank_full, hits.len()),
        };
        results.push(QueryResult {
            query: q.query.clone(), expected: q.expected.clone(), tag: q.tag.clone(),
            rank_full, rank_scoped, scoped_size,
        });
    }
    let rf: Vec<Option<usize>> = results.iter().map(|r| r.rank_full).collect();
    let rs: Vec<Option<usize>> = results.iter().map(|r| r.rank_scoped).collect();
    let (r1f, r3f, mrrf) = metrics(&rf);
    let (r1s, r3s, mrrs) = metrics(&rs);

    let usage = c.store().global_usage_summary(0).await.unwrap_or_default();
    let node_count = usage.total_nodes;
    let usage_total = usage.usage_total;
    let usage_top = usage.usage_max;
    let coverage = crate::latest_report(core).map(|r| r.coverage.coverage_pct).unwrap_or(0.0);
    let concentration = if usage_total > 0 { usage_top as f32 / usage_total as f32 } else { 0.0 };
    let q5 = if node_count >= 1_000_000 { "millions".into() } else if node_count >= 1_000 { "thousands".into() } else { "hundreds (demo)".into() };

    let benefit = mrrs > mrrf + 0.02 || r1s > r1f + 0.02;
    let recommendation = if benefit {
        "GO: tag scoping improves retrieval; proceed P4 (lifecycle) then P5/P6".into()
    } else {
        "NO-GO (or neutral): tag scoping does not improve retrieval on this graph; keep report+usage+tags as manageability tool; defer P4-P6 until a real ingestion graph shows benefit (measure-first)".into()
    };

    let ev = Evidence {
        run_id: uuid::Uuid::now_v7().to_string(),
        generated_at: String::new(),
        results,
        recall_at_1_full: r1f, recall_at_1_scoped: r1s,
        recall_at_3_full: r3f, recall_at_3_scoped: r3s,
        mrr_full: mrrf, mrr_scoped: mrrs,
        coverage_pct: coverage,
        usage_concentration: concentration,
        node_count,
        q5_scale: q5,
        recommendation,
    };
    // ledger
    let mut s = core.as_os_str().to_os_string();
    s.push(".manage.db");
    let ov = rusqlite::Connection::open(std::path::PathBuf::from(s)).map_err(|e| e.to_string())?;
    let summary = serde_json::to_string(&ev).map_err(|e| e.to_string())?;
    ov.execute(
        "INSERT INTO runs(id, mode, generated_at, threshold, summary) VALUES (?1,'measure',strftime('%Y-%m-%dT%H:%M:%fZ','now'),0,?2)",
        rusqlite::params![ev.run_id, summary],
    )
    .map_err(|e| e.to_string())?;
    Ok(ev)
}
