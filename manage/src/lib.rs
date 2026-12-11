//! Epistia Manage — maintenance layer (Manage v0.3). P1: read-only `report`.
//!
//! Reads the core db READ-ONLY (stored embeddings + node_usage); writes only
//! its own overlay store `<db>.manage.db` (ledger + clusters). **Zero model
//! calls** in report: clusters come from stored vectors (cosine + union-find),
//! coverage from tag assignments (none yet at P1), usage from node_usage.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use rusqlite::Connection;
use serde::{Deserialize, Serialize};

pub mod tags;
pub mod measure;

pub const DEFAULT_THRESHOLD: f32 = 0.85;
pub const MAX_CLUSTER: usize = 8;
pub const MAX_CLUSTERS: usize = 200;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Member {
    pub id: String,
    pub label: String,
    pub kind: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cluster {
    pub id: String,
    pub members: Vec<Member>,
    pub min_sim: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Coverage {
    pub total_nodes: i64,
    pub tagged_nodes: i64,
    pub unassigned_nodes: i64,
    pub coverage_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageRow {
    pub id: String,
    pub label: String,
    pub use_count: i64,
    pub recall_hits: i64,
    pub traversal_visits: i64,
    pub judge_inclusions: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub run_id: String,
    pub generated_at: String,
    pub threshold: f32,
    pub clusters: Vec<Cluster>,
    pub coverage: Coverage,
    pub usage_top: Vec<UsageRow>,
    pub usage_total: i64,
}

#[derive(Debug, Clone)]
pub struct ReportOpts {
    pub threshold: f32,
    pub namespace: Option<String>,
}

impl Default for ReportOpts {
    fn default() -> Self {
        Self { threshold: DEFAULT_THRESHOLD, namespace: None }
    }
}

fn overlay_path(core: &Path) -> PathBuf {
    let mut s = core.as_os_str().to_os_string();
    s.push(".manage.db");
    PathBuf::from(s)
}

fn open_overlay(core: &Path) -> rusqlite::Result<Connection> {
    let c = Connection::open(overlay_path(core))?;
    c.execute_batch(
        "CREATE TABLE IF NOT EXISTS runs (
           id TEXT PRIMARY KEY, mode TEXT NOT NULL, generated_at TEXT NOT NULL,
           threshold REAL, summary TEXT NOT NULL);
         CREATE TABLE IF NOT EXISTS clusters (
           id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id), min_sim REAL);
         CREATE TABLE IF NOT EXISTS cluster_member (
           cluster_id TEXT NOT NULL REFERENCES clusters(id),
           node_id TEXT NOT NULL, label TEXT, kind TEXT,
           PRIMARY KEY (cluster_id, node_id));",
    )?;
    Ok(c)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

/// Union-find over relation pairs with cosine >= threshold.
fn cluster(rels: &[(Member, Vec<f32>)], threshold: f32) -> Vec<Vec<usize>> {
    let n = rels.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut Vec<usize>, i: usize) -> usize {
        if p[i] != i {
            let r = find(p, p[i]);
            p[i] = r;
        }
        p[i]
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if cosine(&rels[i].1, &rels[j].1) >= threshold {
                let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                if a != b {
                    parent[b] = a;
                }
            }
        }
    }
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let r = find(&mut parent, i);
        groups.entry(r).or_default().push(i);
    }
    let mut out: Vec<Vec<usize>> = groups.into_values().filter(|g| g.len() >= 2).collect();
    out.sort_by_key(|a| std::cmp::Reverse(a.len()));
    out.truncate(MAX_CLUSTERS);
    for g in out.iter_mut() {
        g.truncate(MAX_CLUSTER);
    }
    out
}

/// P1 report: clusters + coverage + usage, zero model calls. Writes only the
/// manage overlay (ledger + clusters); core reads go through `SqliteStore` / `GraphStore`.
pub fn report(core: &Path, opts: &ReportOpts) -> Result<Report, String> {
    let store = epistia::SqliteStore::open(core).map_err(|e| format!("open core store: {e}"))?;
    let rels: Vec<(Member, Vec<f32>)> = store
        .embedded_relations(opts.namespace.as_deref())
        .map_err(|e| format!("query rels: {e}"))?
        .into_iter()
        .map(|(m, v)| (Member { id: m.id, label: m.label, kind: m.kind }, v))
        .collect();
    let groups = cluster(&rels, opts.threshold);
    let clusters: Vec<Cluster> = groups
        .iter()
        .map(|g| {
            let members: Vec<Member> = g.iter().map(|&i| rels[i].0.clone()).collect();
            let min_sim = g
                .iter()
                .flat_map(|&i| g.iter().map(move |&j| (i, j)))
                .filter(|(i, j)| i < j)
                .map(|(i, j)| cosine(&rels[i].1, &rels[j].1))
                .fold(1.0f32, f32::min);
            Cluster { id: uuid::Uuid::now_v7().to_string(), members, min_sim }
        })
        .collect();

    // coverage: tagged vs unassigned (tags arrive P2; overlay node_label may not exist yet)
    let usage = store
        .global_usage_summary(10)
        .map_err(|e| format!("usage summary: {e}"))?;
    let total_nodes = usage.total_nodes;
    let ov = open_overlay(core).map_err(|e| format!("open overlay: {e}"))?;
    let tagged: i64 = ov
        .query_row(
            "SELECT count(DISTINCT node_id) FROM node_label",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0); // table absent at P1 → 0 tagged
    let coverage = Coverage {
        total_nodes,
        tagged_nodes: tagged,
        unassigned_nodes: total_nodes - tagged,
        coverage_pct: if total_nodes > 0 { 100.0 * tagged as f32 / total_nodes as f32 } else { 0.0 },
    };

    let usage_total = usage.usage_total;
    let usage_top: Vec<UsageRow> = usage
        .top_nodes
        .into_iter()
        .map(|u| UsageRow {
            id: u.id,
            label: u.label,
            use_count: u.use_count,
            recall_hits: u.recall_hits,
            traversal_visits: u.traversal_visits,
            judge_inclusions: u.judge_inclusions,
        })
        .collect();

    let run_id = uuid::Uuid::now_v7().to_string();
    let generated_at = epistia::now_utc_iso();
    let report = Report {
        run_id: run_id.clone(),
        generated_at: generated_at.clone(),
        threshold: opts.threshold,
        clusters,
        coverage,
        usage_top,
        usage_total,
    };
    // ledger + clusters into overlay (the only writes)
    let summary = serde_json::to_string(&report).map_err(|e| e.to_string())?;
    ov.execute(
        "INSERT INTO runs(id, mode, generated_at, threshold, summary) VALUES (?1,'report',?2,?3,?4)",
        rusqlite::params![run_id, generated_at, opts.threshold, summary],
    )
    .map_err(|e| format!("ledger run: {e}"))?;
    for cl in &report.clusters {
        ov.execute(
            "INSERT INTO clusters(id, run_id, min_sim) VALUES (?1,?2,?3)",
            rusqlite::params![cl.id, run_id, cl.min_sim],
        )
        .map_err(|e| format!("ledger cluster: {e}"))?;
        for m in &cl.members {
            ov.execute(
                "INSERT INTO cluster_member(cluster_id, node_id, label, kind) VALUES (?1,?2,?3,?4)",
                rusqlite::params![cl.id, m.id, m.label, m.kind],
            )
            .map_err(|e| format!("ledger member: {e}"))?;
        }
    }
    Ok(report)
}

/// Latest report from the overlay (for View), or None if no run yet.
pub fn latest_report(core: &Path) -> Option<Report> {
    let ov = Connection::open_with_flags(overlay_path(core), rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).ok()?;
    let summary: String = ov
        .query_row("SELECT summary FROM runs WHERE mode='report' ORDER BY generated_at DESC LIMIT 1", [], |r| r.get(0))
        .ok()?;
    serde_json::from_str(&summary).ok()
}
