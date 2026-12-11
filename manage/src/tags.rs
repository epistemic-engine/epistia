//! P2: tag layer (overlay), near-line assignment, directionality, integrity,
//! and calibration. Labels are `kind='label'` nodes in the CORE (embedded, free
//! semantic search); assignments/versions/inverses live in the manage overlay.
//! Assignment is near-line (post-write scan of unassigned nodes), judge-gated,
//! degraded-safe (no judge → unassigned). Writes to core only via core API.

use std::path::Path;

use epistia::{Epistia, Node, Questions, ReasonOpts};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};

pub const DEFAULT_TAG_THRESHOLD: f32 = epistia::DEFAULT_TAG_THRESHOLD;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tag {
    pub id: String,
    pub label: String,
    pub body: String,
    pub directional: bool,
    pub threshold: f32,
    pub version: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Assignment {
    pub node_id: String,
    pub label_id: String,
    pub orientation: Option<String>, // forward|flipped (directional); None categorical
    pub p: f32,
    pub source: String,
}

fn overlay(core: &Path) -> Result<Connection, String> {
    let mut s = core.as_os_str().to_os_string();
    s.push(".manage.db");
    let c = Connection::open(std::path::PathBuf::from(s)).map_err(|e| e.to_string())?;
    c.execute_batch(
        "CREATE TABLE IF NOT EXISTS node_label (
           node_id TEXT NOT NULL, label_id TEXT NOT NULL,
           orientation TEXT, p REAL, source TEXT NOT NULL, run_id TEXT,
           created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
           PRIMARY KEY (node_id, label_id, orientation));
         CREATE TABLE IF NOT EXISTS label_version (
           label_id TEXT NOT NULL, version INTEGER NOT NULL, body TEXT NOT NULL,
           directional INTEGER NOT NULL DEFAULT 0, threshold REAL NOT NULL DEFAULT 0.9,
           created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
           PRIMARY KEY (label_id, version));
         CREATE TABLE IF NOT EXISTS label_inverse (
           rel_a TEXT NOT NULL, rel_b TEXT NOT NULL, CHECK (rel_a < rel_b),
           PRIMARY KEY (rel_a, rel_b));
         CREATE TABLE IF NOT EXISTS calibration (
           node_id TEXT NOT NULL, label_id TEXT NOT NULL, human_label INTEGER NOT NULL,
           created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
           PRIMARY KEY (node_id, label_id));
         CREATE TABLE IF NOT EXISTS tag_review (
           id TEXT PRIMARY KEY, kind TEXT, detail TEXT,
           created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')));
         CREATE TABLE IF NOT EXISTS runs (
           id TEXT PRIMARY KEY, mode TEXT NOT NULL, generated_at TEXT NOT NULL,
           threshold REAL, summary TEXT NOT NULL);
         CREATE TABLE IF NOT EXISTS clusters (
           id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id), min_sim REAL);
         CREATE TABLE IF NOT EXISTS cluster_member (
           cluster_id TEXT NOT NULL REFERENCES clusters(id),
           node_id TEXT NOT NULL, label TEXT, kind TEXT,
           PRIMARY KEY (cluster_id, node_id));",
    )
    .map_err(|e| e.to_string())?;
    Ok(c)
}

async fn open_core(core: &Path) -> Result<Epistia, String> {
    let cfg = epistia::Config::sidecar_for(core).map_err(|e| e.to_string())?.unwrap_or_default();
    let mut b = Epistia::builder().sqlite(core);
    if let Some(ns) = primary_namespace(core) {
        b = b.namespace(ns);
    }
    if let Some(e) = cfg.build_embedder().map_err(|e| e.to_string())? {
        b = b.embedder(e);
    }
    if let Some(j) = cfg.build_judge().map_err(|e| e.to_string())? {
        b = b.judge(j);
    }
    let c = b.build().await.map_err(|e| e.to_string())?;
    Ok(c)
}

/// First namespace present in the db (manage operates on the whole store).
pub fn primary_namespace(core: &Path) -> Option<String> {
    let store = epistia::SqliteStore::open(core).ok()?;
    store.primary_namespace().ok().flatten()
}

/// List tags (label nodes + latest version metadata).
pub async fn list_tags(core: &Path) -> Result<Vec<Tag>, String> {
    let c = open_core(core).await?;
    let ov = overlay(core)?;
    let rows = c
        .store()
        .nodes_by_kind_all_namespaces("label")
        .await
        .map_err(|e| e.to_string())?;
    let mut tags = Vec::new();
    for (id, label, body) in rows {
        let (version, directional, threshold): (i64, bool, f32) = ov
            .query_row(
                "SELECT version, directional, threshold FROM label_version WHERE label_id=?1 ORDER BY version DESC LIMIT 1",
                [&id],
                |r| Ok((r.get(0)?, r.get::<_, i64>(1)? != 0, r.get(2)?)),
            )
            .unwrap_or((1, false, DEFAULT_TAG_THRESHOLD));
        tags.push(Tag { id, label, body, directional, threshold, version });
    }
    Ok(tags)
}

/// Induce a new label: create a `kind='label'` node in core (embedded) + core `label_meta`
/// + legacy manage overlay version row.
pub async fn induce_label(core: &Path, label: &str, body: &str, directional: bool) -> Result<String, String> {
    let c = open_core(core).await?;
    let id = c.add_node(Node::new("label", label, body)).await.map_err(|e| e.to_string())?;
    let _ = c
        .store()
        .upsert_label_meta(
            c.namespace(),
            &id,
            directional,
            DEFAULT_TAG_THRESHOLD,
            "manual",
            None,
        )
        .await;
    let ov = overlay(core)?;
    ov.execute(
        "INSERT INTO label_version(label_id, version, body, directional, threshold) VALUES (?1,1,?2,?3,?4)",
        rusqlite::params![id, body, directional as i64, DEFAULT_TAG_THRESHOLD],
    )
    .map_err(|e| e.to_string())?;
    Ok(id)
}

/// Normalize inverse-sugar: assigning an inverse label forward == canonical flipped.
fn normalize(ov: &Connection, label_id: &str, orientation: Option<String>) -> (String, Option<String>) {
    if orientation.as_deref() != Some("forward") {
        return (label_id.to_string(), orientation);
    }
    // if label_id is the rel_b (inverse) of a pair, canonical = rel_a, orientation flipped
    let canon: Option<String> = ov
        .query_row("SELECT rel_a FROM label_inverse WHERE rel_b=?1", [label_id], |r| r.get(0))
        .ok();
    match canon {
        Some(a) => (a, Some("flipped".to_string())),
        None => (label_id.to_string(), orientation),
    }
}

/// Near-line assignment: scan unassigned relation nodes, judge against the whole
/// tag set (noul categorical / choice{forward,flipped,none} directional), write
/// assignments above per-tag threshold. Degraded-safe: no judge → 0 assigned.
pub async fn assign(core: &Path) -> Result<usize, String> {
    let c = open_core(core).await?;
    assign_with(core, &c).await
}

/// Near-line assignment using a caller-provided `Epistia` instance (also used
/// by offline tests with a mock judge). Chunks questions to `caps.max_questions`
/// (e.g. Kev's 64-field limit) and the discovered state byte budget.
pub async fn assign_with(core: &Path, c: &Epistia) -> Result<usize, String> {
    let judge = match c.judge_provider() {
        Some(j) => j.clone(),
        None => return Ok(0), // degraded: leave unassigned
    };
    let tags = list_tags(core).await?;
    if tags.is_empty() {
        return Ok(0);
    }
    let ov = overlay(core)?;
    let assigned: std::collections::HashSet<String> = ov
        .prepare("SELECT DISTINCT node_id FROM node_label")
        .map_err(|e| e.to_string())?
        .query_map([], |r| r.get::<_, String>(0))
        .map_err(|e| e.to_string())?
        .flatten()
        .collect();
    let rels: Vec<(String, String, String)> = c
        .store()
        .nodes_by_kind_all_namespaces("relation")
        .await
        .map_err(|e| e.to_string())?
        .into_iter()
        .filter(|(id, _, _)| !assigned.contains(id))
        .collect();
    if rels.is_empty() {
        return Ok(0);
    }
    let caps = judge.caps().await.map_err(|e| e.to_string())?;
    let max_q = (caps.max_questions as usize).max(1);
    let budget_bytes = epistia::judge::budget::state_budget(&caps);
    // whole-tag-set state (small generic set fits one state; C1 batch)
    let state = serde_json::json!({
        "tags": tags.iter().map(|t| serde_json::json!({
            "id": t.id, "label": t.label, "body": t.body, "directional": t.directional,
        })).collect::<Vec<_>>(),
    });
    let state_bytes = state.to_string().len();

    // Build question batches bounded by both max_questions (e.g. 64 on Kev)
    // and state + questions byte budget.
    let mut batches: Vec<Questions> = Vec::new();
    let mut current = Questions::new();
    for (rid, rlabel, rbody) in &rels {
        for t in &tags {
            let candidate = if t.directional {
                current.clone().choice_dyn(
                    format!("{rid}|{}", t.id),
                    format!("Read relation '{rlabel}' ({rbody}) subject→object. Does it mean the SUBJECT stands in '{label}' to the OBJECT (forward), the OBJECT to the SUBJECT (flipped), or neither (none)?", label = t.label),
                    vec![
                        ("forward".to_string(), Some("subject→object matches the label direction".to_string())),
                        ("flipped".to_string(), Some("object→subject matches the label direction".to_string())),
                        ("none".to_string(), None),
                    ],
                )
            } else {
                current.clone().noul(
                    format!("{rid}|{}", t.id),
                    format!("Does tag '{label}' ({body}) apply to relation '{rlabel}' ({rbody})?", label = t.label, body = t.body, rlabel = rlabel, rbody = rbody),
                )
            };
            let exceeds = candidate.len() > max_q || state_bytes + candidate.serialized_len() > budget_bytes;
            if exceeds && !current.is_empty() {
                batches.push(current);
                let fresh = Questions::new();
                current = if t.directional {
                    fresh.choice_dyn(
                        format!("{rid}|{}", t.id),
                        format!("Read relation '{rlabel}' ({rbody}) subject→object. Does it mean the SUBJECT stands in '{label}' to the OBJECT (forward), the OBJECT to the SUBJECT (flipped), or neither (none)?", label = t.label),
                        vec![
                            ("forward".to_string(), Some("subject→object matches the label direction".to_string())),
                            ("flipped".to_string(), Some("object→subject matches the label direction".to_string())),
                            ("none".to_string(), None),
                        ],
                    )
                } else {
                    fresh.noul(
                        format!("{rid}|{}", t.id),
                        format!("Does tag '{label}' ({body}) apply to relation '{rlabel}' ({rbody})?", label = t.label, body = t.body, rlabel = rlabel, rbody = rbody),
                    )
                };
            } else {
                current = candidate;
            }
        }
    }
    if !current.is_empty() {
        batches.push(current);
    }

    let mut all_answers = std::collections::BTreeMap::new();
    for batch in &batches {
        let jud = judge.ask(&state, batch, &ReasonOpts::default()).await.map_err(|e| e.to_string())?;
        all_answers.extend(jud.answers);
    }

    let mut count = 0;
    let run_id = uuid::Uuid::now_v7().to_string();
    for (rid, _, _) in &rels {
        for t in &tags {
            let key = format!("{rid}|{}", t.id);
            let Some(a) = all_answers.get(&key) else { continue };
            let (p, orient) = if t.directional {
                match &a.value {
                    epistia::AnswerValue::Choice(w) if w == "forward" => (a.probability, Some("forward".to_string())),
                    epistia::AnswerValue::Choice(w) if w == "flipped" => (a.probability, Some("flipped".to_string())),
                    _ => (0.0, None),
                }
            } else {
                match &a.value {
                    epistia::AnswerValue::Bool(true) => (a.probability, None),
                    _ => (0.0, None),
                }
            };
            if p >= t.threshold && orient.is_some() || (!t.directional && p >= t.threshold) {
                let (canon, orient) = normalize(&ov, &t.id, orient);
                ov.execute(
                    "INSERT OR REPLACE INTO node_label(node_id,label_id,orientation,p,source,run_id) VALUES (?1,?2,?3,?4,'nearline',?5)",
                    rusqlite::params![rid, canon, orient, p, run_id],
                )
                .map_err(|e| e.to_string())?;
                // Also persist in core schema v4 `node_label` so epistia-ask / MCP / View see it directly.
                let core_orient = orient.as_deref().unwrap_or("categorical");
                let _ = c
                    .store()
                    .upsert_node_label(
                        c.namespace(),
                        rid,
                        &canon,
                        core_orient,
                        p,
                        "nearline",
                        None,
                    )
                    .await;
                count += 1;
            }
        }
    }
    check_integrity(core).await?;
    Ok(count)
}

/// Integrity vs relation_inverse: inverse relations must carry opposite orientation.
pub async fn check_integrity(core: &Path) -> Result<Vec<String>, String> {
    let c = open_core(core).await?;
    let ov = overlay(core)?;
    let pairs = c
        .store()
        .all_relation_inverses()
        .await
        .map_err(|e| e.to_string())?;
    let mut mismatches = Vec::new();
    for (a, b) in pairs {
        let oa: Option<String> = ov.query_row("SELECT orientation FROM node_label WHERE node_id=?1 AND orientation IS NOT NULL LIMIT 1", [&a], |r| r.get(0)).ok();
        let ob: Option<String> = ov.query_row("SELECT orientation FROM node_label WHERE node_id=?1 AND orientation IS NOT NULL LIMIT 1", [&b], |r| r.get(0)).ok();
        if let (Some(x), Some(y)) = (oa, ob) {
            if x == y {
                let detail = format!("inverse pair {a}/{b} both orientation={x}");
                ov.execute(
                    "INSERT INTO tag_review(id, kind, detail) VALUES (?1,'integrity',?2)",
                    rusqlite::params![uuid::Uuid::now_v7().to_string(), detail],
                )
                .map_err(|e| e.to_string())?;
                mismatches.push(detail);
            }
        }
    }
    Ok(mismatches)
}

/// Tag members (node_id, orientation, p) for View tag filter / traversal.
pub fn tag_members(core: &Path, label_id: &str) -> Result<Vec<Assignment>, String> {
    let ov = overlay(core)?;
    let mut stmt = ov
        .prepare("SELECT node_id,label_id,orientation,p,source FROM node_label WHERE label_id=?1")
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map([label_id], |r| {
            Ok(Assignment { node_id: r.get(0)?, label_id: r.get(1)?, orientation: r.get(2)?, p: r.get(3)?, source: r.get(4)? })
        })
        .map_err(|e| e.to_string())?
        .flatten()
        .collect();
    Ok(rows)
}

/// Calibration sample (human-labelled node×tag) + per-tag threshold.
pub fn add_calibration(core: &Path, node_id: &str, label_id: &str, human_label: bool) -> Result<(), String> {
    let ov = overlay(core)?;
    ov.execute(
        "INSERT OR REPLACE INTO calibration(node_id,label_id,human_label) VALUES (?1,?2,?3)",
        rusqlite::params![node_id, label_id, human_label as i64],
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

pub fn set_threshold(core: &Path, label_id: &str, threshold: f32) -> Result<(), String> {
    let ov = overlay(core)?;
    ov.execute(
        "UPDATE label_version SET threshold=?2 WHERE label_id=?1 AND version=(SELECT max(version) FROM label_version WHERE label_id=?1)",
        rusqlite::params![label_id, threshold],
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}
