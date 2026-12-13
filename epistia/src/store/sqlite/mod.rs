//! `SqliteStore` — one file, WAL, FTS5 + (lazy) vec0.
//!
//! Rules enforced here:
//! - `schema.sql` is the verified spec, embedded verbatim (do not retype).
//! - `node_vec` is created lazily on first embedder configuration; its whole
//!   lifecycle is core-owned — no trigger may reference it (Degraded Mode).
//! - `meta` guards refuse a different embedder model/dimension.
//! - Ids are UUIDv7; slugs are unique per namespace.
//!
//! The store is **synchronous** (rusqlite); the async `GraphStore` impl in
//! `graph_store.rs` runs each call on a blocking thread via `spawn_blocking`.

mod graph_store;
mod migrate;
mod read_models;
mod search;
mod symbolic;
mod writes;

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, Once};

use rusqlite::{Connection, OptionalExtension};

use crate::error::{Error, Result};
use crate::graph;
use crate::model::{
    normalize_layer_name, validate_prop_path, validate_props_object, Hit, Node, NodeFilter,
    PropFilter,
};

use migrate::migrate;

fn node_from_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<Node> {
    Ok(Node {
        id: Some(r.get(0)?),
        kind: r.get(1)?,
        label: r.get(2)?,
        slug: r.get(3)?,
        body: r.get(4)?,
        confidence: r.get(5)?,
        source_id: r.get(6)?,
        layer: r.get(7)?,
        props: parse_props_col(r.get(8)?),
        deleted_at: r.get(9)?,
        valid_from: r.get(10)?,
        valid_until: r.get(11)?,
    })
}

struct ReconstructedEdge {
    id: String,
    src: String,
    dst: String,
    rel_id: String,
    weight: f64,
    judge_p: Option<f64>,
    status: String,
    evidence: Option<String>,
    valid_from: Option<String>,
    valid_until: Option<String>,
    layer: String,
    props: Option<serde_json::Value>,
    created_at: String,
    alias_induced_self_loop: bool,
    source_count: usize,
    age_days: f64,
}

fn parse_props_col(raw: Option<String>) -> Option<serde_json::Value> {
    raw.and_then(|s| match serde_json::from_str(&s) {
        Ok(v) => Some(v),
        Err(e) => {
            eprintln!("epistia WARN: malformed JSON in node.props: {e}");
            None
        }
    })
}

fn serialize_props_opt(props: &Option<serde_json::Value>) -> Result<Option<String>> {
    match props {
        Some(v) => {
            validate_props_object(v)?;
            serde_json::to_string(v)
                .map(Some)
                .map_err(|e| Error::Other(format!("props serialization: {e}")))
        }
        None => Ok(None),
    }
}

fn json_scalar_to_sql(val: &serde_json::Value) -> Result<rusqlite::types::Value> {
    use rusqlite::types::Value as SqlVal;
    match val {
        serde_json::Value::Null => Ok(SqlVal::Null),
        // SQLite json_extract() returns integers 1/0 for JSON booleans true/false.
        serde_json::Value::Bool(b) => Ok(SqlVal::Integer(if *b { 1 } else { 0 })),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(SqlVal::Integer(i))
            } else if let Some(u) = n.as_u64() {
                if u <= i64::MAX as u64 {
                    Ok(SqlVal::Integer(u as i64))
                } else {
                    Ok(SqlVal::Real(u as f64))
                }
            } else if let Some(f) = n.as_f64() {
                Ok(SqlVal::Real(f))
            } else {
                Err(Error::Other("unsupported JSON number in PropFilter".into()))
            }
        }
        serde_json::Value::String(s) => Ok(SqlVal::Text(s.clone())),
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => Err(Error::Other(
            "PropFilter scalar predicate requires string, number, boolean, or null".into(),
        )),
    }
}

fn build_node_filter_where(
    namespace: &str,
    filter: &NodeFilter,
) -> Result<(String, Vec<rusqlite::types::Value>)> {
    use rusqlite::types::Value as SqlVal;

    let mut clauses: Vec<String> = vec!["namespace = ?1".to_string()];
    if filter.only_deleted {
        clauses.push("deleted_at IS NOT NULL".to_string());
    } else if !filter.include_deleted {
        clauses.push("deleted_at IS NULL".to_string());
    }
    if !filter.include_aliases {
        clauses.push("NOT EXISTS (SELECT 1 FROM node_alias na WHERE na.alias_id = node.id)".to_string());
    }
    let mut params: Vec<SqlVal> = vec![SqlVal::Text(namespace.to_string())];

    let push = |params: &mut Vec<SqlVal>, v: SqlVal| -> String {
        params.push(v);
        format!("?{}", params.len())
    };

    if let Some(raw_ts) = &filter.as_of {
        let ts = crate::temporal::normalize_timestamp(raw_ts)?;
        let ph = push(&mut params, SqlVal::Text(ts));
        clauses.push(format!(
            "(valid_from IS NULL OR valid_from <= {ph}) AND (valid_until IS NULL OR valid_until > {ph})"
        ));
    }

    // Merge `kind` and `kinds`.
    let has_explicit_kinds_filter = filter.kind.is_some() || filter.kinds.is_some();
    let mut norm_kinds: Vec<String> = Vec::new();
    if let Some(k) = &filter.kind {
        let nk = normalize_label(k);
        if !nk.is_empty() && !norm_kinds.contains(&nk) {
            norm_kinds.push(nk);
        }
    }
    if let Some(ks) = &filter.kinds {
        for k in ks {
            let nk = normalize_label(k);
            if !nk.is_empty() && !norm_kinds.contains(&nk) {
                norm_kinds.push(nk);
            }
        }
    }
    if has_explicit_kinds_filter {
        if norm_kinds.is_empty() {
            clauses.push("1 = 0".to_string());
        } else {
            let phs: Vec<String> = norm_kinds
                .into_iter()
                .map(|k| push(&mut params, SqlVal::Text(k)))
                .collect();
            clauses.push(format!("lower(trim(kind)) IN ({})", phs.join(", ")));
        }
    } else if !filter.include_metanodes {
        clauses.push("kind NOT IN ('relation', 'label', 'summary')".to_string());
    }

    // Layers filter.
    if let Some(ls) = &filter.layers {
        if ls.is_empty() {
            clauses.push("1 = 0".to_string());
        } else {
            let mut phs = Vec::with_capacity(ls.len());
            for l in ls {
                let nl = normalize_layer_name(l)?;
                phs.push(push(&mut params, SqlVal::Text(nl)));
            }
            clauses.push(format!("layer IN ({})", phs.join(", ")));
        }
    }

    // Slug prefix filter (escaped LIKE).
    if let Some(prefix) = &filter.slug_prefix {
        if !prefix.is_empty() {
            let mut escaped = String::with_capacity(prefix.len() + 1);
            for ch in prefix.chars() {
                match ch {
                    '\\' | '%' | '_' => {
                        escaped.push('\\');
                        escaped.push(ch);
                    }
                    _ => escaped.push(ch),
                }
            }
            escaped.push('%');
            let p = push(&mut params, SqlVal::Text(escaped));
            clauses.push(format!("slug LIKE {p} ESCAPE '\\'"));
        }
    }

    // Structured JSON property predicates.
    for pred in &filter.props {
        match pred {
            PropFilter::Eq(path, val) => {
                let jp = validate_prop_path(path)?;
                let pp = push(&mut params, SqlVal::Text(jp));
                if val.is_null() {
                    clauses.push(format!("json_extract(props, {pp}) IS NULL"));
                } else {
                    let vp = push(&mut params, json_scalar_to_sql(val)?);
                    clauses.push(format!("json_extract(props, {pp}) = {vp}"));
                }
            }
            PropFilter::Ne(path, val) => {
                let jp = validate_prop_path(path)?;
                let pp = push(&mut params, SqlVal::Text(jp));
                if val.is_null() {
                    clauses.push(format!("json_extract(props, {pp}) IS NOT NULL"));
                } else {
                    let vp = push(&mut params, json_scalar_to_sql(val)?);
                    clauses.push(format!(
                        "(json_extract(props, {pp}) IS NULL OR json_extract(props, {pp}) != {vp})"
                    ));
                }
            }
            PropFilter::In(path, vals) => {
                let jp = validate_prop_path(path)?;
                if vals.is_empty() {
                    clauses.push("1 = 0".to_string());
                } else {
                    let pp = push(&mut params, SqlVal::Text(jp));
                    let mut has_null = false;
                    let mut vphs = Vec::new();
                    for v in vals {
                        if v.is_null() {
                            has_null = true;
                        } else {
                            vphs.push(push(&mut params, json_scalar_to_sql(v)?));
                        }
                    }
                    let mut parts = Vec::new();
                    if !vphs.is_empty() {
                        parts.push(format!(
                            "json_extract(props, {pp}) IN ({})",
                            vphs.join(", ")
                        ));
                    }
                    if has_null {
                        parts.push(format!("json_extract(props, {pp}) IS NULL"));
                    }
                    clauses.push(format!("({})", parts.join(" OR ")));
                }
            }
            PropFilter::NotIn(path, vals) => {
                let jp = validate_prop_path(path)?;
                if vals.is_empty() {
                    clauses.push("1 = 1".to_string());
                } else {
                    let pp = push(&mut params, SqlVal::Text(jp));
                    let mut has_null = false;
                    let mut vphs = Vec::new();
                    for v in vals {
                        if v.is_null() {
                            has_null = true;
                        } else {
                            vphs.push(push(&mut params, json_scalar_to_sql(v)?));
                        }
                    }
                    if has_null {
                        if vphs.is_empty() {
                            clauses.push(format!("json_extract(props, {pp}) IS NOT NULL"));
                        } else {
                            clauses.push(format!(
                                "(json_extract(props, {pp}) IS NOT NULL AND json_extract(props, {pp}) NOT IN ({}))",
                                vphs.join(", ")
                            ));
                        }
                    } else {
                        clauses.push(format!(
                            "(json_extract(props, {pp}) IS NULL OR json_extract(props, {pp}) NOT IN ({}))",
                            vphs.join(", ")
                        ));
                    }
                }
            }
            PropFilter::Gte(path, val)
            | PropFilter::Lte(path, val)
            | PropFilter::Gt(path, val)
            | PropFilter::Lt(path, val) => {
                if val.is_null() {
                    return Err(Error::Other(
                        "PropFilter range comparison cannot compare against null".into(),
                    ));
                }
                let op = match pred {
                    PropFilter::Gte(..) => ">=",
                    PropFilter::Lte(..) => "<=",
                    PropFilter::Gt(..) => ">",
                    PropFilter::Lt(..) => "<",
                    _ => unreachable!(),
                };
                let jp = validate_prop_path(path)?;
                let pp = push(&mut params, SqlVal::Text(jp));
                let vp = push(&mut params, json_scalar_to_sql(val)?);
                clauses.push(format!("json_extract(props, {pp}) {op} {vp}"));
            }
            PropFilter::Exists(path) => {
                let jp = validate_prop_path(path)?;
                let pp = push(&mut params, SqlVal::Text(jp));
                clauses.push(format!("json_type(props, {pp}) IS NOT NULL"));
            }
            PropFilter::MissingOrEq(path, val) => {
                let jp = validate_prop_path(path)?;
                let pp = push(&mut params, SqlVal::Text(jp));
                if val.is_null() {
                    clauses.push(format!("json_extract(props, {pp}) IS NULL"));
                } else {
                    let vp = push(&mut params, json_scalar_to_sql(val)?);
                    clauses.push(format!(
                        "(json_extract(props, {pp}) IS NULL OR json_extract(props, {pp}) = {vp})"
                    ));
                }
            }
            PropFilter::MissingOrLte(path, val) => {
                if val.is_null() {
                    return Err(Error::Other(
                        "PropFilter::MissingOrLte cannot compare against null".into(),
                    ));
                }
                let jp = validate_prop_path(path)?;
                let pp = push(&mut params, SqlVal::Text(jp));
                let vp = push(&mut params, json_scalar_to_sql(val)?);
                clauses.push(format!(
                    "(json_extract(props, {pp}) IS NULL OR json_extract(props, {pp}) <= {vp})"
                ));
            }
            PropFilter::MissingOrGt(path, val) => {
                if val.is_null() {
                    return Err(Error::Other(
                        "PropFilter::MissingOrGt cannot compare against null".into(),
                    ));
                }
                let jp = validate_prop_path(path)?;
                let pp = push(&mut params, SqlVal::Text(jp));
                let vp = push(&mut params, json_scalar_to_sql(val)?);
                clauses.push(format!(
                    "(json_extract(props, {pp}) IS NULL OR json_extract(props, {pp}) > {vp})"
                ));
            }
        }
    }

    Ok((clauses.join(" AND "), params))
}

/// Node usage channels (index into the delta array).
pub const CH_RECALL: usize = 0;
pub const CH_TRAVERSAL: usize = 1;
pub const CH_JUDGE: usize = 2;
pub const CH_TAG: usize = 3;
const CH_COLS: [&str; 4] = ["recall_hits", "traversal_visits", "judge_inclusions", "tag_selections"];

/// Edge usage channels.
pub const CH_EDGE_TRAVERSAL: usize = 0;
pub const CH_EDGE_JUDGE: usize = 1;
const EDGE_CH_COLS: [&str; 2] = ["traversal_visits", "judge_inclusions"];

#[derive(Default)]
struct UsageBuf {
    deltas: std::collections::HashMap<String, [i64; 4]>,
    edge_deltas: std::collections::HashMap<String, [i64; 2]>,
    last_flush: Option<std::time::Instant>,
}

#[derive(Clone)]
pub struct SqliteStore {
    conn: Arc<Mutex<Connection>>,
    usage: Arc<Mutex<UsageBuf>>,
}

impl SqliteStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        register_sqlite_vec();
        Self::from_connection(Connection::open(path)?)
    }

    pub fn open_in_memory() -> Result<Self> {
        register_sqlite_vec();
        Self::from_connection(Connection::open_in_memory()?)
    }

    fn from_connection(mut conn: Connection) -> Result<Self> {
        // Apply connection-level pragmas outside any transaction so reopened DBs always
        // inherit WAL + busy_timeout and `migrate` can run DDL atomically in transactions.
        conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA busy_timeout = 5000;")?;
        migrate(&mut conn)?;
        Ok(Self { conn: Arc::new(Mutex::new(conn)), usage: Arc::new(Mutex::new(UsageBuf::default())) })
    }

    /// Record usage deltas (buffered; flushed at ~1s or 64 deltas). Cheap:
    /// no synchronous hot-row write on the access path (Manage MD5).
    pub fn record_usage(&self, ids: &[String], channel: usize) {
        if ids.is_empty() || channel > 3 {
            return;
        }
        let mut buf = self.usage.lock().expect("usage mutex");
        for id in ids {
            let d = buf.deltas.entry(id.clone()).or_default();
            d[channel] += 1;
        }
        let due = buf.deltas.len() + buf.edge_deltas.len() >= 64
            || buf.last_flush.map(|t| t.elapsed() >= std::time::Duration::from_secs(1)).unwrap_or(true);
        if due {
            Self::flush_buf(&self.conn, &mut buf);
        }
    }

    /// Record edge usage deltas (buffered; flushed alongside `node_usage`).
    pub fn record_edge_usage(&self, ids: &[String], channel: usize) {
        if ids.is_empty() || channel > 1 {
            return;
        }
        let mut buf = self.usage.lock().expect("usage mutex");
        for id in ids {
            let d = buf.edge_deltas.entry(id.clone()).or_default();
            d[channel] += 1;
        }
        let due = buf.deltas.len() + buf.edge_deltas.len() >= 64
            || buf.last_flush.map(|t| t.elapsed() >= std::time::Duration::from_secs(1)).unwrap_or(true);
        if due {
            Self::flush_buf(&self.conn, &mut buf);
        }
    }

    /// Force-flush buffered node + edge usage (tests / shutdown).
    pub fn flush_usage(&self) {
        let mut buf = self.usage.lock().expect("usage mutex");
        Self::flush_buf(&self.conn, &mut buf);
    }

    fn flush_buf(conn: &Arc<Mutex<Connection>>, buf: &mut UsageBuf) {
        if buf.deltas.is_empty() && buf.edge_deltas.is_empty() {
            buf.last_flush = Some(std::time::Instant::now());
            return;
        }
        let c = conn.lock().expect("store mutex");
        let now = "strftime('%Y-%m-%dT%H:%M:%fZ','now')";
        for (id, d) in buf.deltas.drain() {
            let total: i64 = d.iter().sum();
            let _ = c.execute(
                &format!(
                    "INSERT INTO node_usage(node_id, use_count, {c0}, {c1}, {c2}, {c3}, first_used_at, last_used_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, {now}, {now})
                     ON CONFLICT(node_id) DO UPDATE SET
                       use_count = use_count + ?2,
                       {c0} = {c0} + ?3, {c1} = {c1} + ?4, {c2} = {c2} + ?5, {c3} = {c3} + ?6,
                       last_used_at = {now}",
                    c0 = CH_COLS[0], c1 = CH_COLS[1], c2 = CH_COLS[2], c3 = CH_COLS[3], now = now
                ),
                rusqlite::params![id, total, d[0], d[1], d[2], d[3]],
            );
        }
        for (id, d) in buf.edge_deltas.drain() {
            let total: i64 = d.iter().sum();
            let _ = c.execute(
                &format!(
                    "INSERT INTO edge_usage(edge_id, use_count, {c0}, {c1}, first_used_at, last_used_at)
                     VALUES (?1, ?2, ?3, ?4, {now}, {now})
                     ON CONFLICT(edge_id) DO UPDATE SET
                       use_count = use_count + ?2,
                       {c0} = {c0} + ?3, {c1} = {c1} + ?4,
                       last_used_at = {now}",
                    c0 = EDGE_CH_COLS[0], c1 = EDGE_CH_COLS[1], now = now
                ),
                rusqlite::params![id, total, d[0], d[1]],
            );
        }
        buf.last_flush = Some(std::time::Instant::now());
    }

    /// Usage aggregates for a set of nodes (for re-rank / display).
    /// Optional usage-based re-rank prior (Manage §5.2, default OFF).
    /// Multiplies rrf by (1 + w * ln(1+use_count) * recency_decay); re-orders.
    pub(super) fn apply_usage_weight(&self, hits: &mut [Hit], w: f32) {
        if w <= 0.0 || hits.is_empty() {
            return;
        }
        let ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
        let usage = self.usage_for(&ids);
        for h in hits.iter_mut() {
            if let Some((count, age_days)) = usage.get(&h.id) {
                let recency = 0.5f32.powf((*age_days as f32) / 30.0);
                let factor = (1.0 + (*count as f32)).ln() * recency;
                h.rrf *= 1.0 + w * factor;
            }
        }
        hits.sort_by(|a, b| b.rrf.partial_cmp(&a.rrf).unwrap_or(std::cmp::Ordering::Equal));
        for (i, h) in hits.iter_mut().enumerate() {
            h.rank = (i + 1) as u32;
        }
    }

    /// Usage aggregates for a set of nodes: (use_count, age_days).
    pub fn usage_for(&self, ids: &[String]) -> std::collections::HashMap<String, (i64, f64)> {
        let mut out = std::collections::HashMap::new();
        if ids.is_empty() {
            return out;
        }
        let c = self.conn();
        let ph = (1..=ids.len()).map(|i| format!("?{i}")).collect::<Vec<_>>().join(",");
        match c.prepare(&format!("SELECT node_id, use_count, (julianday('now') - julianday(last_used_at)) FROM node_usage WHERE node_id IN ({ph})")) {
            Ok(mut stmt) => {
                let refs: Vec<&dyn rusqlite::ToSql> = ids.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
                match stmt.query_map(refs.as_slice(), |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?, r.get::<_, Option<f64>>(2)?.unwrap_or(0.0)))) {
                    Ok(rows) => {
                        for row in rows {
                            match row {
                                Ok(r) => {
                                    out.insert(r.0, (r.1, r.2));
                                }
                                Err(e) => eprintln!("epistia WARN: node_usage row read failed: {e}"),
                            }
                        }
                    }
                    Err(e) => eprintln!("epistia WARN: node_usage query failed: {e}"),
                }
            }
            Err(e) => eprintln!("epistia WARN: node_usage prepare failed: {e}"),
        }
        out
    }

    /// Detailed read/access counters and age for a batch of nodes.
    pub fn node_usage_stats(
        &self,
        namespace: &str,
        ids: &[String],
    ) -> std::collections::HashMap<String, crate::model::NodeUsage> {
        let mut out = std::collections::HashMap::new();
        if ids.is_empty() {
            return out;
        }
        self.flush_usage();
        let c = self.conn();
        let ph = graph::placeholders_from(ids.len(), 2);
        let sql = format!(
            "SELECT n.id, n.created_at, MAX(0.0, julianday('now') - julianday(n.created_at)),
                    COALESCE(u.use_count, 0), COALESCE(u.recall_hits, 0),
                    COALESCE(u.traversal_visits, 0), COALESCE(u.judge_inclusions, 0),
                    COALESCE(u.tag_selections, 0), u.first_used_at, u.last_used_at
             FROM node n
             LEFT JOIN node_usage u ON u.node_id = n.id
             WHERE n.namespace = ?1 AND n.id IN ({ph})"
        );
        let mut refs: Vec<&dyn rusqlite::ToSql> = vec![&namespace];
        for id in ids {
            refs.push(id);
        }
        if let Ok(mut stmt) = c.prepare(&sql) {
            if let Ok(rows) = stmt.query_map(refs.as_slice(), |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    crate::model::NodeUsage {
                        created_at: r.get(1)?,
                        age_days: r.get::<_, Option<f64>>(2)?.unwrap_or(0.0),
                        use_count: r.get(3)?,
                        recall_hits: r.get(4)?,
                        traversal_visits: r.get(5)?,
                        judge_inclusions: r.get(6)?,
                        tag_selections: r.get(7)?,
                        first_used_at: r.get(8)?,
                        last_used_at: r.get(9)?,
                    },
                ))
            }) {
                for (id, st) in rows.flatten() {
                    out.insert(id, st);
                }
            }
        }
        out
    }

    /// Detailed read/access counters and age for a batch of edges.
    pub fn edge_usage_stats(
        &self,
        namespace: &str,
        ids: &[String],
    ) -> std::collections::HashMap<String, crate::model::EdgeUsage> {
        let mut out = std::collections::HashMap::new();
        if ids.is_empty() {
            return out;
        }
        self.flush_usage();
        let c = self.conn();
        let ph = graph::placeholders_from(ids.len(), 2);
        let sql = format!(
            "SELECT e.id, e.created_at, MAX(0.0, julianday('now') - julianday(e.created_at)),
                    COALESCE(u.use_count, 0), COALESCE(u.traversal_visits, 0),
                    COALESCE(u.judge_inclusions, 0), u.first_used_at, u.last_used_at
             FROM edge e
             LEFT JOIN edge_usage u ON u.edge_id = e.id
             WHERE e.namespace = ?1 AND e.id IN ({ph})"
        );
        let mut refs: Vec<&dyn rusqlite::ToSql> = vec![&namespace];
        for id in ids {
            refs.push(id);
        }
        if let Ok(mut stmt) = c.prepare(&sql) {
            if let Ok(rows) = stmt.query_map(refs.as_slice(), |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    crate::model::EdgeUsage {
                        created_at: r.get(1)?,
                        age_days: r.get::<_, Option<f64>>(2)?.unwrap_or(0.0),
                        use_count: r.get(3)?,
                        traversal_visits: r.get(4)?,
                        judge_inclusions: r.get(5)?,
                        first_used_at: r.get(6)?,
                        last_used_at: r.get(7)?,
                    },
                ))
            }) {
                for (id, st) in rows.flatten() {
                    out.insert(id, st);
                }
            }
        }
        out
    }

    /// Record an action (query embedding + tags used) for later reuse (MD5).
    pub fn record_action(&self, query_embedding: &[f32], tag_ids: &[String]) -> Result<()> {
        let blob: Vec<u8> = query_embedding.iter().flat_map(|f| f.to_le_bytes()).collect();
        let tags = serde_json::to_string(tag_ids).unwrap_or_default();
        self.conn().execute(
            "INSERT INTO action_memory(id, query_embedding, tag_ids, use_count, last_used_at)
             VALUES (?1, ?2, ?3, 1, strftime('%Y-%m-%dT%H:%M:%fZ','now'))",
            rusqlite::params![uuid::Uuid::now_v7().to_string(), blob, tags],
        )?;
        Ok(())
    }

    /// Suggest tags from similar past actions (KNN cosine over query embeddings).
    /// Returns (tag_ids, similarity) decaying suggestion priors, not hard filters.
    pub fn action_suggestions(&self, query_embedding: &[f32], k: usize) -> Vec<(Vec<String>, f32)> {
        let c = self.conn();
        let mut rows: Vec<(Vec<f32>, Vec<String>, f64)> = Vec::new();
        if let Ok(mut stmt) = c.prepare("SELECT query_embedding, tag_ids, (julianday('now') - julianday(last_used_at)) FROM action_memory") {
            if let Ok(it) = stmt.query_map([], |r| {
                Ok((r.get::<_, Vec<u8>>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<f64>>(2)?.unwrap_or(0.0)))
            }) {
                for row in it.flatten() {
                    let emb: Vec<f32> = row.0.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                    let tags: Vec<String> = serde_json::from_str(&row.1).unwrap_or_default();
                    rows.push((emb, tags, row.2));
                }
            }
        }
        let mut scored: Vec<(Vec<String>, f32)> = rows
            .iter()
            .map(|(emb, tags, age)| {
                let dot: f32 = emb.iter().zip(query_embedding).map(|(a, b)| a * b).sum();
                let na: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
                let nb: f32 = query_embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
                let cos = if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) };
                let decay = 0.5f32.powf((*age as f32) / 30.0);
                (tags.clone(), cos * decay)
            })
            .filter(|(_, s)| *s > 0.5)
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        scored
    }

    /// Internal seam for tests and later phases (search, judge).
    /// **Do not call other `SqliteStore` methods while holding this guard** —
    /// the mutex is not reentrant and they will deadlock.
    /// Direct connection handle (internal / SQLite-specific tests only; not on `GraphStore`).
    #[doc(hidden)]
    pub fn conn(&self) -> MutexGuard<'_, Connection> {
        self.conn.lock().expect("store mutex poisoned")
    }

}

// -- helpers ------------------------------------------------------------------

fn check_layer_writable(conn: &Connection, namespace: &str, layer: &str) -> Result<()> {
    let ro: Option<i64> = conn
        .query_row(
            "SELECT readonly FROM layer_meta WHERE namespace = ?1 AND name = ?2",
            rusqlite::params![namespace, layer],
            |r| r.get(0),
        )
        .optional()?;
    if ro.unwrap_or(0) != 0 {
        return Err(Error::Other(format!(
            "layer '{layer}' in namespace '{namespace}' is read-only; write refused"
        )));
    }
    Ok(())
}

fn normalize_label(s: &str) -> String {
    s.trim().to_lowercase()
}

fn cosine_from_blob(a: &[f32], blob: &[u8]) -> Option<f32> {
    if blob.len() != a.len() * 4 || a.is_empty() {
        return None;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let (chunks, _) = blob.as_chunks::<4>();
    for (x, chunk) in a.iter().zip(chunks) {
        let y = f32::from_le_bytes(*chunk) as f64;
        let xf = *x as f64;
        dot += xf * y;
        na += xf * xf;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 0.0 {
        None
    } else {
        Some((dot / denom) as f32)
    }
}

fn find_word_boundary_span(haystack_lower: &str, needle_lower: &str) -> Option<(usize, usize)> {
    let mut start = 0;
    while let Some(rel) = haystack_lower[start..].find(needle_lower) {
        let idx = start + rel;
        let end = idx + needle_lower.len();
        let before_ok = haystack_lower[..idx]
            .chars()
            .next_back()
            .map(|c| !c.is_alphanumeric())
            .unwrap_or(true);
        let after_ok = haystack_lower[end..]
            .chars()
            .next()
            .map(|c| !c.is_alphanumeric())
            .unwrap_or(true);
        if before_ok && after_ok {
            return Some((idx, end));
        }
        start = end;
    }
    None
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn hit_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<(String, String, String)> {
    Ok((row.get(0)?, row.get(1)?, row.get(2)?))
}

/// sqlite-vec is statically linked; register it once per process so every
/// connection opened afterwards has vec0 available (pattern from the
/// sqlite-vec crate's own tests).
fn register_sqlite_vec() {
    static VEC_INIT: Once = Once::new();
    VEC_INIT.call_once(|| unsafe {
        type AutoExtFn = unsafe extern "C" fn(
            *mut rusqlite::ffi::sqlite3,
            *mut *mut std::ffi::c_char,
            *const rusqlite::ffi::sqlite3_api_routines,
        ) -> std::ffi::c_int;
        rusqlite::ffi::sqlite3_auto_extension(Some(std::mem::transmute::<*const (), AutoExtFn>(
            sqlite_vec::sqlite3_vec_init as *const (),
        )));
    });
}

fn node_vec_exists(conn: &Connection) -> bool {
    conn.query_row(
        "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'node_vec'",
        [],
        |r| r.get::<_, i64>(0),
    )
    .map(|n| n > 0)
    .unwrap_or(false)
}


#[cfg(test)]
mod tests {
    use super::migrate::{
        migrate_v9, split_node_vec, SCHEMA, SCHEMA_V2, SCHEMA_V3, SCHEMA_V4, SCHEMA_V5, SCHEMA_V6,
        SCHEMA_V7, SCHEMA_V8,
    };
    use super::super::meta;
    use super::*;
    use crate::model::{Edge, EdgeEvidenceInput, EdgeStatus, HitSource, NodeUpdate, RecallOpts};
    use uuid::Uuid;

    fn store() -> SqliteStore {
        SqliteStore::open_in_memory().unwrap()
    }

    fn counts(conn: &Connection) -> (i64, i64, i64) {
        let q = |t: &str| {
            conn.query_row("SELECT count(*) FROM sqlite_master WHERE type = ?1", [t], |r| r.get(0))
                .unwrap()
        };
        (q("table"), q("view"), q("trigger"))
    }

    #[test]
    fn migration_creates_verified_schema_minus_lazy_vec() {
        let s = store();
        let conn = s.conn();
        // node_vec is lazy: 15 - 1 = 14, plus v2/v3 usage tables (3),
        // v4 tag tables (2), v6 corroboration table (1), v7 layer_meta (1),
        // and v9 app tables (app_documents, app_threads, app_messages,
        // app_audit_events + sqlite_sequence) + v10 node_alias = 27 tables until first embedder config.
        // Triggers: 11 (9 from v9 + node_alias_check_ins + node_alias_check_upd).
        assert_eq!(counts(&conn), (29, 3, 11));
        assert_eq!(meta::get(&conn, "schema_version").unwrap().as_deref(), Some("10"));
        assert!(!node_vec_exists(&conn));
    }

    #[test]
    fn add_node_and_text_recall() {
        let s = store();
        let id = s.add_node("a", Node::new("entity", "Mimir", "PostgreSQL server").slug("mimir")).unwrap();
        s.add_node("a", Node::new("entity", "Saga", "Wiki server")).unwrap();
        let hits = s.recall("a", "postgresql", &RecallOpts::text_only(10)).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, id);
        assert_eq!(hits[0].rank, 1);
        assert!((hits[0].rrf - 1.0 / 61.0).abs() < 1e-6);
        assert_eq!(hits[0].via, HitSource::Text);
        assert!(hits[0].p_relevant.is_none());
        // UUIDv7 minted
        assert_eq!(id.len(), 36);
    }

    #[test]
    fn recall_is_namespace_isolated_and_kind_filterable() {
        let s = store();
        s.add_node("a", Node::new("entity", "Mimir", "database")).unwrap();
        s.add_node("a", Node::new("fact", "DB host", "database runs on mimir")).unwrap();
        s.add_node("b", Node::new("entity", "Mimir", "database")).unwrap();
        s.add_node("a", Node::new("relation", "runs on", "database hosting relation")).unwrap();
        s.add_node("a", Node::new("label", "infrastructure", "database infrastructure tag")).unwrap();
        // Default recall returns content nodes in namespace "a" only (excludes namespace "b" and metanodes)
        let hits = s.recall("a", "database", &RecallOpts::text_only(10)).unwrap();
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().all(|h| h.kind != "relation" && h.kind != "label"));
        // Explicit kind filter still finds relations and labels
        let rels = s.recall("a", "database", &RecallOpts::text_only(10).kind("relation")).unwrap();
        assert_eq!(rels.len(), 1);
        assert_eq!(rels[0].kind, "relation");
        let labels = s.recall("a", "database", &RecallOpts::text_only(10).kind("label")).unwrap();
        assert_eq!(labels.len(), 1);
        assert_eq!(labels[0].kind, "label");
    }

    #[test]
    fn slug_unique_per_namespace() {
        let s = store();
        s.add_node("a", Node::new("entity", "Mimir", "").slug("mimir")).unwrap();
        let dup = s.add_node("a", Node::new("entity", "Mimir clone", "").slug("mimir"));
        assert!(dup.is_err());
        s.add_node("b", Node::new("entity", "Mimir", "").slug("mimir")).unwrap();
        s.add_node("a", Node::new("entity", "No slug 1", "")).unwrap();
        s.add_node("a", Node::new("entity", "No slug 2", "")).unwrap();
    }

    #[test]
    fn edge_integrity_triggers() {
        let s = store();
        let n1 = s.add_node("a", Node::new("entity", "Mimir", "")).unwrap();
        let n2 = s.add_node("a", Node::new("entity", "Sindri", "")).unwrap();
        let rel = s.add_node("a", Node::new("relation", "runs on", "hosted on")).unwrap();
        let e = s.add_edge("a", Edge::proposed(&n1, &rel, &n2)).unwrap();
        assert_eq!(e.len(), 36);
        // rel_id must be a relation node
        assert!(s.add_edge("a", Edge::proposed(&n1, &n1, &n2)).is_err());
        // cross-namespace edge rejected (D26)
        let nb = s.add_node("b", Node::new("entity", "Other", "")).unwrap();
        assert!(s.add_edge("a", Edge::proposed(&n1, &rel, &nb)).is_err());
        // status defaults to proposed
        let status: String = s.conn()
            .query_row("SELECT status FROM edge WHERE id = ?1", [&e], |r| r.get(0))
            .unwrap();
        assert_eq!(status, EdgeStatus::Proposed.as_str());
    }

    #[test]
    fn delete_works_without_node_vec_and_cleans_fts() {
        let s = store();
        let id = s.add_node("a", Node::new("entity", "Mimir", "database")).unwrap();
        assert_eq!(s.recall("a", "mimir", &RecallOpts::text_only(10)).unwrap().len(), 1);
        s.delete_node("a", &id).unwrap(); // degraded mode: no node_vec exists
        assert!(s.recall("a", "mimir", &RecallOpts::text_only(10)).unwrap().is_empty());
    }

    #[test]
    fn meta_guard_refuses_foreign_embedder() {
        let s = store();
        s.set_embedder("qwen3-embedding:4b", 1024).unwrap();
        assert!(s.node_vec_exists());
        let err = s.set_embedder("other-model", 1024).unwrap_err();
        assert!(matches!(err, Error::EmbedderMismatch { .. }));
        let err = s.set_embedder("qwen3-embedding:4b", 512).unwrap_err();
        assert!(matches!(err, Error::EmbedderMismatch { .. }));
        // same config again is fine
        s.set_embedder("qwen3-embedding:4b", 1024).unwrap();
    }

    #[test]
    fn update_node_fields_and_fts_sync() {
        let s = store();
        let id = s.add_node("a", Node::new("entity", "Mimir", "database")).unwrap();
        assert!(s.update_node("a", &id, &NodeUpdate { body: Some("wiki server".into()), ..Default::default() }).unwrap());
        assert!(s.recall("a", "database", &RecallOpts::text_only(10)).unwrap().is_empty());
        assert_eq!(s.recall("a", "wiki", &RecallOpts::text_only(10)).unwrap().len(), 1);
        assert!(!s.update_node("a", "nonexistent", &NodeUpdate { label: Some("x".into()), ..Default::default() }).unwrap());
    }

    #[test]
    fn reopen_file_keeps_schema_and_data() {
        let dir = std::env::temp_dir().join(format!("epistia-test-{}", Uuid::now_v7()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.db");
        let id = {
            let s = SqliteStore::open(&path).unwrap();
            s.add_node("a", Node::new("entity", "Mimir", "database")).unwrap()
        };
        let s = SqliteStore::open(&path).unwrap();
        let hits = s.recall("a", "mimir", &RecallOpts::text_only(10)).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, id);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn edge_evidence_corroboration_lifecycle() {
        let s = store();
        let a = s.add_node("ns", Node::new("entity", "Mem0", "Memory system")).unwrap();
        let b = s.add_node("ns", Node::new("entity", "Neo4j", "Graph DB")).unwrap();
        let rel = s.add_node("ns", Node::new("relation", "uses", "Uses component")).unwrap();
        let s1 = s.add_source("paper-1.md", None, "Mem0 mentions Neo4j.").unwrap();
        let s2 = s.add_source("paper-2.md", None, "Mem0 stores graph relations in Neo4j.").unwrap();
        let s3 = s.add_source("paper-3.md", None, "Unrelated text.").unwrap();

        let eid = s.add_edge("ns", Edge::proposed(&a, &rel, &b)).unwrap();
        assert!(s.upsert_edge_evidence("ns", EdgeEvidenceInput {
            edge_id: eid.clone(),
            source_id: s1.clone(),
            section: Some("§2".into()),
            quote: Some("Mem0 mentions Neo4j.".into()),
            note: None,
        }).unwrap());
        // Same source_id with identical quote is idempotent (anti-echo-chamber)
        s.record_edge_evidence_judgement("ns", &eid, &s1, 0.62, None).unwrap();
        assert!(!s.upsert_edge_evidence("ns", EdgeEvidenceInput {
            edge_id: eid.clone(),
            source_id: s1.clone(),
            section: Some("§2".into()),
            quote: Some("Mem0 mentions Neo4j.".into()),
            note: None,
        }).unwrap());
        let (p1, st1) = s.recompute_edge_corroboration("ns", &eid, 0.70, 0.20).unwrap().unwrap();
        assert!((p1 - 0.62).abs() < 1e-5);
        assert_eq!(st1, EdgeStatus::Tentative);

        // Second independent source corroborates -> crosses 0.70 -> promotes to Confirmed!
        assert!(s.upsert_edge_evidence("ns", EdgeEvidenceInput {
            edge_id: eid.clone(),
            source_id: s2.clone(),
            section: Some("§4".into()),
            quote: Some("Mem0 stores graph relations in Neo4j.".into()),
            note: None,
        }).unwrap());
        s.record_edge_evidence_judgement("ns", &eid, &s2, 0.64, None).unwrap();
        let (p2, st2) = s.recompute_edge_corroboration("ns", &eid, 0.70, 0.20).unwrap().unwrap();
        assert!(p2 >= 0.70, "expected promotion >= 0.70, got {p2}");
        assert_eq!(st2, EdgeStatus::Confirmed);
        assert_eq!(s.edge_source_counts("ns", std::slice::from_ref(&eid)).unwrap().get(&eid), Some(&2));

        // Rehabilitation of a rejected edge by a strong new source
        let eid2 = s.add_edge("ns", Edge::proposed(&b, &rel, &a)).unwrap();
        s.upsert_edge_evidence("ns", EdgeEvidenceInput {
            edge_id: eid2.clone(),
            source_id: s3.clone(),
            section: None,
            quote: Some("Unrelated text.".into()),
            note: None,
        }).unwrap();
        s.record_edge_evidence_judgement("ns", &eid2, &s3, 0.25, None).unwrap();
        let (_, st_rej) = s.recompute_edge_corroboration("ns", &eid2, 0.70, 0.20).unwrap().unwrap();
        assert_eq!(st_rej, EdgeStatus::Rejected);
        // find_edge_by_endpoints_and_rel finds the rejected edge so a strong new source can rehabilitate it
        let found = s.find_edge_by_endpoints_and_rel("ns", &b, "uses", &a).unwrap().unwrap();
        assert_eq!(found.id, eid2);
        assert_eq!(found.status, "rejected");
        s.upsert_edge_evidence("ns", EdgeEvidenceInput {
            edge_id: eid2.clone(),
            source_id: s2.clone(),
            section: None,
            quote: Some("Strong proof".into()),
            note: None,
        }).unwrap();
        s.record_edge_evidence_judgement("ns", &eid2, &s2, 0.85, None).unwrap();
        let (p_rehab, st_rehab) = s.recompute_edge_corroboration("ns", &eid2, 0.70, 0.20).unwrap().unwrap();
        assert!((p_rehab - 0.85).abs() < 1e-5);
        assert_eq!(st_rehab, EdgeStatus::Confirmed);

        // Human-reviewed edges keep their manual status even if corroboration recomputes
        s.review_edge("ns", &eid2, EdgeStatus::Rejected, Some("human override")).unwrap();
        let (_, st_manual) = s.recompute_edge_corroboration("ns", &eid2, 0.70, 0.20).unwrap().unwrap();
        assert_eq!(st_manual, EdgeStatus::Rejected);
    }

    #[test]
    fn v9_to_v10_fts5_migration_is_multilingual_and_excludes_soft_deleted() {
        let path = std::env::temp_dir().join(format!("epistia_v9_v10_{}.db", uuid::Uuid::now_v7()));

        // Build a genuine v9 SQLite database with the legacy English `porter unicode61` FTS5 table.
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch("PRAGMA foreign_keys = ON;").unwrap();
            let (batch, _) = split_node_vec(SCHEMA).unwrap();
            let v9_batch = batch.replace("tokenize='unicode61 remove_diacritics 2'", "tokenize='porter unicode61'");
            conn.execute_batch(&v9_batch).unwrap();
            conn.execute_batch(SCHEMA_V2).unwrap();
            conn.execute_batch(SCHEMA_V3).unwrap();
            conn.execute_batch(SCHEMA_V4).unwrap();
            conn.execute_batch(SCHEMA_V5).unwrap();
            conn.execute_batch(SCHEMA_V6).unwrap();
            conn.execute_batch(SCHEMA_V7).unwrap();
            conn.execute_batch(SCHEMA_V8).unwrap();
            migrate_v9(&conn).unwrap();
            meta::set(&conn, "schema_version", "9").unwrap();

            // Insert Dutch/diacritic active nodes + 1 soft-deleted node + 1 judged proposed edge + 1 unjudged proposed edge
            conn.execute(
                "INSERT INTO node (id, namespace, kind, label, body, layer) VALUES
                 ('n-active', 'nl', 'concept', 'Belastingplichtige', 'Een coöperatie betaalt een éénmalig tarief.', 'base'),
                 ('n-deleted', 'nl', 'concept', 'Verwijderde Coöperatie', 'Deze coöperatie is soft-deleted en mag niet terugkomen.', 'base'),
                 ('n-rel', 'nl', 'relation', 'geldt_voor', 'relation', 'base')",
                [],
            )
            .unwrap();
            conn.execute(
                "UPDATE node SET deleted_at = '2026-01-01T00:00:00.000Z' WHERE id = 'n-deleted'",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO edge (id, namespace, src, dst, rel_id, status, judge_p, layer) VALUES
                 ('e-judged', 'nl', 'n-active', 'n-active', 'n-rel', 'proposed', 0.61, 'base'),
                 ('e-unjudged', 'nl', 'n-active', 'n-active', 'n-rel', 'proposed', NULL, 'base')",
                [],
            )
            .unwrap();
        }

        // Open with SqliteStore::open -> runs migrate_v10 automatically
        let store = SqliteStore::open(&path).unwrap();
        {
            let conn = store.conn();
            assert_eq!(meta::get(&conn, "schema_version").unwrap().as_deref(), Some("10"));

            // Verify FTS5 DDL uses unicode61 remove_diacritics 2 (no porter)
            let fts_sql: String = conn
                .query_row(
                    "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'node_fts'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert!(fts_sql.contains("unicode61 remove_diacritics 2"), "got: {fts_sql}");
            assert!(!fts_sql.contains("porter"), "got: {fts_sql}");
        }

        // Diacritic-insensitive Dutch recall matches active node and NEVER surfaces soft-deleted node
        for q in ["belastingplichtige", "cooperatie", "coöperatie", "eenmalig", "éénmalig"] {
            let hits = store.recall("nl", q, &RecallOpts::text_only(10)).unwrap();
            assert_eq!(hits.len(), 1, "query '{q}' should match only n-active, got {hits:?}");
            assert_eq!(hits[0].id, "n-active");
        }

        // Phase 1 backfill verified alongside Phase 2
        let e_judged = store.get_edge("nl", "e-judged").unwrap().unwrap();
        let e_unjudged = store.get_edge("nl", "e-unjudged").unwrap().unwrap();
        assert_eq!(e_judged.status, "tentative");
        assert_eq!(e_unjudged.status, "proposed");

        let _ = std::fs::remove_file(&path);
    }

    /// Reference equivalence proof: the 4-arm indexed bidirectional `walk_sql` MUST
    /// produce the exact same `(id, depth)` result set as the legacy `JOIN edge_resolved`
    /// query across `node_alias`, `relation_alias`, `via`, `layers`, `as_of`, `edge_props`,
    /// `tentative` / `proposed` / `confirmed`, soft-deleted targets, and alias seeds.
    #[test]
    fn bidirectional_walk_sql_matches_legacy_edge_resolved_reference() {
        use crate::{ExpandOpts, LayerMeta, PropFilter};

        let s = store();
        let ns = "eq";
        let src_doc = s.add_source("eq://test", None, "equivalence test source").unwrap();
        let add_judged = |edge: Edge, p: f32| -> String {
            let eid = s.add_edge(ns, edge).unwrap();
            s.upsert_edge_evidence(
                ns,
                EdgeEvidenceInput {
                    edge_id: eid.clone(),
                    source_id: src_doc.clone(),
                    section: None,
                    quote: Some("test quote".into()),
                    note: None,
                },
            )
            .unwrap();
            s.record_edge_evidence_judgement(ns, &eid, &src_doc, p, None)
                .unwrap();
            s.recompute_edge_corroboration(ns, &eid, 0.70, 0.20).unwrap();
            eid
        };

        s.upsert_layer(ns, LayerMeta::new("analysis")).unwrap();
        s.upsert_layer(ns, LayerMeta::new("draft")).unwrap();

        let n0 = s.add_node(ns, Node::new("topic", "N0", "Root")).unwrap();
        let n1 = s.add_node(ns, Node::new("topic", "N1", "Canon 1")).unwrap();
        let a1 = s.add_node(ns, Node::new("topic", "N1_alias", "Alias of N1")).unwrap();
        let n2 = s.add_node(ns, Node::new("topic", "N2", "Node 2")).unwrap();
        let n3 = s
            .add_node(ns, Node::new("topic", "N3", "Analysis node").layer("analysis"))
            .unwrap();
        let n4 = s.add_node(ns, Node::new("topic", "N4", "Canon 4")).unwrap();
        let a4 = s.add_node(ns, Node::new("topic", "N4_alias", "Alias of N4")).unwrap();
        let n5 = s
            .add_node(ns, Node::new("topic", "N5", "Draft node").layer("draft"))
            .unwrap();
        let n_del = s.add_node(ns, Node::new("topic", "NDel", "Deleted")).unwrap();
        let n_exp = s
            .add_node(
                ns,
                Node::new("topic", "NExp", "Expired 2024")
                    .valid_from("2024-01-01")
                    .valid_until("2025-01-01"),
            )
            .unwrap();

        let r_uses = s.add_node(ns, Node::new("relation", "uses", "Uses")).unwrap();
        let r_employs = s.add_node(ns, Node::new("relation", "employs", "Employs")).unwrap();
        let r_other = s.add_node(ns, Node::new("relation", "other", "Other")).unwrap();
        s.conn
            .lock()
            .unwrap()
            .execute(
                "INSERT INTO relation_alias(alias_id, canonical_id) VALUES (?1, ?2)",
                [&r_employs, &r_uses],
            )
            .unwrap();

        // Edges attached to canonical nodes AND raw alias nodes (incoming & outgoing)
        let _e01 = add_judged(
            Edge::proposed(&n0, &r_uses, &a1).props(serde_json::json!({"dataset": "SciFact"})),
            0.95,
        );
        let _e12 = add_judged(
            Edge::proposed(&a1, &r_employs, &n2).props(serde_json::json!({"dataset": "SciFact"})),
            0.92,
        );
        let _e23 = add_judged(
            Edge::proposed(&n2, &r_uses, &n3)
                .layer("analysis")
                .props(serde_json::json!({"dataset": "LoCoMo"})),
            0.90,
        );
        // Reverse edge pointing INTO alias a4 from n3, and outgoing from n4 to n5
        let _e34 = add_judged(Edge::proposed(&n3, &r_other, &a4).layer("analysis"), 0.88);
        let _e45 = add_judged(Edge::proposed(&n4, &r_uses, &n5).layer("draft"), 0.85);
        // Tentative (0.62 vs 0.42), unjudged proposed, rejected, deleted target, and temporal edges
        let _e_tent_hi = add_judged(Edge::proposed(&n0, &r_other, &n2), 0.62);
        let _e_tent_lo = add_judged(Edge::proposed(&n2, &r_other, &n4), 0.42);
        let _e_prop = s.add_edge(ns, Edge::proposed(&n0, &r_other, &n4)).unwrap();
        let _e_rej = add_judged(Edge::proposed(&n0, &r_other, &n5), 0.10);
        let _e_del = add_judged(Edge::proposed(&n0, &r_uses, &n_del), 0.95);
        let _e_exp = add_judged(
            Edge::proposed(&n0, &r_uses, &n_exp)
                .valid_from("2024-01-01")
                .valid_until("2025-01-01"),
            0.95,
        );

        s.alias_node(ns, &a1, &n1, None, Some(0.96), None).unwrap();
        s.alias_node(ns, &a4, &n4, None, Some(0.95), None).unwrap();
        s.soft_delete_node(ns, &n_del).unwrap();

        // Exact legacy reference SQL (`JOIN edge_resolved t ON (t.src = w.id OR t.dst = w.id)`)
        let legacy_bi_sql = |opts: &ExpandOpts| -> String {
            let n_seeds = opts.seeds.len();
            let seed_ph = graph::placeholders_from(n_seeds, 2);
            let is_pit = opts.as_of.is_some();
            let mut param = n_seeds + 2;
            let via_clause = match &opts.via {
                Some(ids) if !ids.is_empty() => {
                    let ph = graph::placeholders_from(ids.len(), param);
                    param += ids.len();
                    format!(" AND t.rel_id IN ({ph})")
                }
                _ => String::new(),
            };
            let hops_param = param;
            param += 1;
            let has_ts = is_pit || !opts.include_expired;
            let (ts_clause, seed_ts_clause, tn_ts_clause) = if has_ts {
                let ts_param = param;
                param += 1;
                (
                    format!(
                        " AND (t.valid_from IS NULL OR t.valid_from <= ?{ts_param}) AND (t.valid_until IS NULL OR t.valid_until > ?{ts_param})"
                    ),
                    format!(
                        " AND (valid_from IS NULL OR valid_from <= ?{ts_param}) AND (valid_until IS NULL OR valid_until > ?{ts_param})"
                    ),
                    format!(
                        " AND (tn.valid_from IS NULL OR tn.valid_from <= ?{ts_param}) AND (tn.valid_until IS NULL OR tn.valid_until > ?{ts_param})"
                    ),
                )
            } else {
                (String::new(), String::new(), String::new())
            };
            let effective_min_p = if opts.include_proposed || opts.strict_confirmed {
                None
            } else {
                opts.min_tentative_p
            };
            let min_p_param = if effective_min_p.is_some() {
                let mp = param;
                param += 1;
                Some(mp)
            } else {
                None
            };
            let (seed_layer_clause, edge_layer_clause, target_layer_clause_bi) = match &opts.layers {
                Some(ls) if !ls.is_empty() => {
                    let ph = graph::placeholders_from(ls.len(), param);
                    param += ls.len();
                    (
                        format!(" AND layer IN ({ph})"),
                        format!(" AND t.layer IN ({ph})"),
                        format!(
                            " AND EXISTS (SELECT 1 FROM node tn WHERE tn.id = CASE WHEN t.src = w.id THEN t.dst ELSE t.src END AND tn.deleted_at IS NULL{tn_ts_clause} AND tn.layer IN ({ph}))"
                        ),
                    )
                }
                _ => (
                    String::new(),
                    String::new(),
                    format!(
                        " AND EXISTS (SELECT 1 FROM node tn WHERE tn.id = CASE WHEN t.src = w.id THEN t.dst ELSE t.src END AND tn.deleted_at IS NULL{tn_ts_clause})"
                    ),
                ),
            };
            let (edge_props_clause, _) =
                graph::sqlite_prop_filters_sql("t.props", &opts.edge_props, &mut param).unwrap();
            let status = graph::status_filter_sql("t", is_pit, opts.include_proposed, min_p_param);
            format!(
                "WITH RECURSIVE walk(id, depth) AS (
                   SELECT id, 0 FROM node WHERE namespace = ?1 AND deleted_at IS NULL{seed_ts_clause} AND id IN ({seed_ph}){seed_layer_clause}
                   UNION
                   SELECT CASE WHEN t.src = w.id THEN t.dst ELSE t.src END, w.depth + 1
                   FROM walk w JOIN edge_resolved t ON (t.src = w.id OR t.dst = w.id)
                   WHERE w.depth < ?{hops_param} AND {status}{via_clause}{ts_clause}{edge_layer_clause}{edge_props_clause}{target_layer_clause_bi}
                 )
                 SELECT id, MIN(depth) AS depth FROM walk GROUP BY id ORDER BY depth, id"
            )
        };

        let run_query = |sql: &str, opts: &ExpandOpts, has_ts: bool, has_min_p: bool, prop_vals: &[serde_json::Value]| -> Vec<(String, u32)> {
            let prop_sql: Vec<rusqlite::types::Value> = prop_vals
                .iter()
                .map(|v| json_scalar_to_sql(v).unwrap())
                .collect();
            let cutoff_ts: Option<String> = if has_ts {
                Some(match &opts.as_of {
                    Some(raw) => crate::temporal::normalize_timestamp(raw).unwrap(),
                    None => "2026-06-01T00:00:00.000Z".to_string(),
                })
            } else {
                None
            };
            let min_p_val: Option<f64> = if has_min_p {
                opts.min_tentative_p.map(|p| p as f64)
            } else {
                None
            };
            let layers: Vec<String> = opts
                .layers
                .as_ref()
                .map(|ls| ls.iter().map(|l| l.trim().to_ascii_lowercase()).collect())
                .unwrap_or_default();
            let hops = opts.hops as i64;
            let ns_str = ns.to_string();
            let mut refs: Vec<&dyn rusqlite::ToSql> = Vec::new();
            refs.push(&ns_str);
            for seed in &opts.seeds {
                refs.push(seed);
            }
            if let Some(via) = &opts.via {
                for r in via {
                    refs.push(r);
                }
            }
            refs.push(&hops);
            if let Some(ts) = &cutoff_ts {
                refs.push(ts);
            }
            if let Some(mp) = &min_p_val {
                refs.push(mp);
            }
            for l in &layers {
                refs.push(l);
            }
            for pv in &prop_sql {
                refs.push(pv);
            }
            let conn = s.conn.lock().unwrap();
            let mut stmt = conn.prepare(sql).unwrap();
            stmt.query_map(rusqlite::params_from_iter(refs), |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, u32>(1)?))
            })
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap()
        };

        let scenarios: Vec<(&str, ExpandOpts)> = vec![
            ("1hop_from_n0", ExpandOpts::from(&[&n0]).hops(1).bidirectional(true)),
            ("4hop_from_n0_all", ExpandOpts::from(&[&n0]).hops(4).bidirectional(true)),
            ("4hop_from_n5_reverse_through_aliases", ExpandOpts::from(&[&n5]).hops(4).bidirectional(true)),
            ("2hop_from_canonical_alias_n1", ExpandOpts::from(&[&n1]).hops(2).bidirectional(true)),
            ("2hop_from_raw_alias_seed_a1", ExpandOpts::from(&[&a1]).hops(2).bidirectional(true)),
            ("4hop_via_uses_includes_aliased_employs", ExpandOpts::from(&[&n0]).hops(4).bidirectional(true).via(&[&r_uses])),
            ("4hop_layers_base_only", ExpandOpts::from(&[&n0]).hops(4).bidirectional(true).layers(&["base"])),
            ("4hop_layers_base_and_analysis", ExpandOpts::from(&[&n0]).hops(4).bidirectional(true).layers(&["base", "analysis"])),
            ("2hop_as_of_2024_includes_n_exp", ExpandOpts::from(&[&n0]).hops(2).bidirectional(true).as_of("2024-06-01")),
            ("2hop_as_of_2026_excludes_n_exp", ExpandOpts::from(&[&n0]).hops(2).bidirectional(true).as_of("2026-06-01")),
            ("2hop_include_expired", ExpandOpts::from(&[&n0]).hops(2).bidirectional(true).include_expired(true)),
            ("2hop_min_tentative_p_0_55", ExpandOpts::from(&[&n0]).hops(2).bidirectional(true).min_tentative_p(Some(0.55))),
            ("2hop_include_proposed", ExpandOpts::from(&[&n0]).hops(2).bidirectional(true).include_proposed(true)),
            ("3hop_edge_prop_scifact", ExpandOpts::from(&[&n0]).hops(3).bidirectional(true).edge_prop(PropFilter::Eq("dataset".into(), serde_json::json!("SciFact")))),
            ("3hop_multi_seed_n0_and_n4", ExpandOpts::from(&[&n0, &n4]).hops(3).bidirectional(true)),
        ];

        for (name, opts) in scenarios {
            let (new_sql, _last, has_ts, has_min_p, prop_vals) = graph::walk_sql(&opts).unwrap();
            let old_sql = legacy_bi_sql(&opts);
            let new_res = run_query(&new_sql, &opts, has_ts, has_min_p, &prop_vals);
            let old_res = run_query(&old_sql, &opts, has_ts, has_min_p, &prop_vals);
            assert_eq!(
                new_res, old_res,
                "4-arm walk_sql diverged from legacy edge_resolved SQL on scenario '{name}'"
            );
        }
    }
}
