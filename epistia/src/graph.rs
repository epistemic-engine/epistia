//! Graph traversal: k-hop expansion over `edge_resolved` / `edge_traversable`
//! (D24/D25), depth-ordered, `confirmed` edges only by default.
//!
//! The walk queries are the verified ones from `Epistia Core.md` §7: a single
//! recursive term (SQLite allows only one), with inverse flips precomputed in
//! the `edge_traversable` view rather than expressed in the walk.

use crate::error::{Error, Result};
use crate::model::{validate_prop_path, PropFilter};

#[derive(Debug, Clone)]
pub struct ExpandOpts {
    pub seeds: Vec<String>,
    /// Default 2 (§7 pipeline).
    pub hops: u8,
    /// Restrict traversal to resolved relation ids (§7 two-step: recall
    /// kind='relation' first, then pass the ids here).
    pub via: Option<Vec<String>>,
    /// Walk `edge_traversable` instead of `edge_resolved` (D24).
    pub follow_inverses: bool,
    /// Walk both outgoing (`src -> dst`) and incoming (`dst -> src`) edges
    /// without altering the stored edge orientation in `SubgraphEdge`.
    pub bidirectional: bool,
    /// Default false: `confirmed` only (plus `tentative` edges when `min_tentative_p`
    /// is set). True admits ALL `proposed` and `tentative` edges regardless of `judge_p`;
    /// `rejected` edges are never traversed.
    pub include_proposed: bool,
    /// Optional lower bound on `judge_p` for `tentative` edges (e.g. `Some(0.50)`).
    /// Ignored when `include_proposed` is `true` or `strict_confirmed` is `true`.
    pub min_tentative_p: Option<f32>,
    /// Explicitly restrict traversal to `confirmed` (or point-in-time `superseded`)
    /// edges only, overriding the database's default `include_tentative` policy.
    pub strict_confirmed: bool,
    /// Optional point-in-time ISO-8601 timestamp (`as_of`). When `Some`, traverses
    /// edges (`confirmed` or `superseded`) valid at `as_of` (`[valid_from, valid_until)`).
    /// When `None` (default), traverses active `confirmed` edges valid at `now`
    /// (unless `include_expired = true`).
    pub as_of: Option<String>,
    /// Optional transaction/system-time ISO-8601 timestamp (`known_at`, Schema v10).
    /// When `Some`, reconstructs the graph state known at `known_at` (`created_at <= known_at`,
    /// `edge_history` & `node_version`, and alias links created `<= known_at`).
    pub known_at: Option<String>,
    /// When `true` (and `as_of` is `None`), disables validity-interval filtering so
    /// expired/future edges are also returned.
    pub include_expired: bool,
    /// Optional overlay layer filter (`None` = all layers in namespace).
    pub layers: Option<Vec<String>>,
    /// Optional parameterized `edge.props` predicates applied during walk & edge collection (Schema v10).
    pub edge_props: Vec<PropFilter>,
}

impl ExpandOpts {
    pub fn from(seeds: &[impl AsRef<str>]) -> Self {
        Self {
            seeds: seeds.iter().map(|s| s.as_ref().to_string()).collect(),
            hops: 2,
            via: None,
            follow_inverses: false,
            bidirectional: false,
            include_proposed: false,
            min_tentative_p: None,
            strict_confirmed: false,
            as_of: None,
            known_at: None,
            include_expired: false,
            layers: None,
            edge_props: Vec::new(),
        }
    }

    pub fn hops(mut self, hops: u8) -> Self {
        self.hops = hops;
        self
    }

    pub fn via(mut self, rel_ids: &[impl AsRef<str>]) -> Self {
        self.via = Some(rel_ids.iter().map(|s| s.as_ref().to_string()).collect());
        self
    }

    pub fn follow_inverses(mut self, yes: bool) -> Self {
        self.follow_inverses = yes;
        self
    }

    pub fn bidirectional(mut self, yes: bool) -> Self {
        self.bidirectional = yes;
        self
    }

    pub fn include_proposed(mut self, yes: bool) -> Self {
        self.include_proposed = yes;
        self
    }

    pub fn min_tentative_p(mut self, p: Option<f32>) -> Self {
        self.min_tentative_p = p;
        if p.is_some() {
            self.strict_confirmed = false;
        }
        self
    }

    pub fn strict_confirmed(mut self, yes: bool) -> Self {
        self.strict_confirmed = yes;
        if yes {
            self.min_tentative_p = None;
        }
        self
    }

    pub fn as_of(mut self, ts: impl Into<String>) -> Self {
        self.as_of = Some(ts.into());
        self
    }

    pub fn as_of_opt(mut self, ts: Option<String>) -> Self {
        self.as_of = ts;
        self
    }

    pub fn known_at(mut self, ts: impl Into<String>) -> Self {
        self.known_at = Some(ts.into());
        self
    }

    pub fn known_at_opt(mut self, ts: Option<String>) -> Self {
        self.known_at = ts;
        self
    }

    pub fn include_expired(mut self, yes: bool) -> Self {
        self.include_expired = yes;
        self
    }

    pub fn layers(mut self, layers: &[impl AsRef<str>]) -> Self {
        self.layers = Some(layers.iter().map(|s| s.as_ref().to_string()).collect());
        self
    }

    pub fn layers_opt(mut self, layers: Option<Vec<String>>) -> Self {
        self.layers = layers;
        self
    }

    pub fn edge_prop(mut self, pred: PropFilter) -> Self {
        self.edge_props.push(pred);
        self
    }

    pub fn edge_props(mut self, preds: Vec<PropFilter>) -> Self {
        self.edge_props = preds;
        self
    }
}

#[derive(Debug, Clone)]
pub struct SubgraphNode {
    pub id: String,
    pub label: String,
    pub kind: String,
    pub depth: u32,
    pub layer: String,
}

#[derive(Debug, Clone)]
pub struct SubgraphEdge {
    pub id: String,
    pub src: String,
    pub dst: String,
    pub rel_id: String,
    pub weight: f64,
    pub judge_p: Option<f64>,
    pub status: String,
    /// Decay- and certainty-weighted ordering score (§7 pipeline step 4).
    pub score: f64,
    /// Number of distinct corroborating sources recorded in `edge_evidence` (0 if legacy).
    pub source_count: usize,
    pub valid_from: Option<String>,
    pub valid_until: Option<String>,
    pub layer: String,
    pub props: Option<serde_json::Value>,
}

impl SubgraphEdge {
    pub fn is_tentative(&self) -> bool {
        self.status == "tentative"
    }

    pub fn certainty(&self, min_tentative_p: f32) -> &'static str {
        crate::corroboration::edge_certainty_band(&self.status, self.judge_p, min_tentative_p)
    }
}

#[derive(Debug, Clone, Default)]
pub struct Subgraph {
    /// Depth-ordered, nearest ring first — the budget planner (Phase 3/4)
    /// consumes rings in this order.
    pub nodes: Vec<SubgraphNode>,
    /// Ordered by `score` descending.
    pub edges: Vec<SubgraphEdge>,
}

/// Recency decay (§7 step 4). **Policy is deliberately unset in v1**: with
/// `half_life_days = None` the score is just the edge confidence
/// (`judge_p`, falling back to `weight`). The budget planner tunes this
/// against measured escalation rates, not guesses.
#[derive(Debug, Clone, Default)]
pub struct Decay {
    pub half_life_days: Option<f64>,
}

impl Decay {
    pub fn score(&self, weight: f64, judge_p: Option<f64>, age_days: f64) -> f64 {
        let base = judge_p.unwrap_or(weight);
        match self.half_life_days {
            Some(h) if h > 0.0 => base * 0.5f64.powf(age_days / h),
            _ => base,
        }
    }

    /// Status-aware score: `confirmed` edges keep full confidence, while
    /// `tentative` / `proposed` edges are quadratically damped (`p²`) so
    /// confirmed paths always outrank tentative paths.
    pub fn score_for_status(
        &self,
        status: &str,
        weight: f64,
        judge_p: Option<f64>,
        age_days: f64,
    ) -> f64 {
        let base = crate::corroboration::edge_confidence_weight(status, judge_p, weight);
        match self.half_life_days {
            Some(h) if h > 0.0 => base * 0.5f64.powf(age_days / h),
            _ => base,
        }
    }
}

pub(crate) fn status_filter_sql(
    alias: &str,
    is_point_in_time: bool,
    include_proposed: bool,
    min_tentative_param: Option<usize>,
) -> String {
    if include_proposed {
        if is_point_in_time {
            format!("{alias}.status IN ('confirmed', 'tentative', 'proposed', 'superseded')")
        } else {
            format!("{alias}.status IN ('confirmed', 'tentative', 'proposed')")
        }
    } else if let Some(mp) = min_tentative_param {
        if is_point_in_time {
            format!(
                "({alias}.status IN ('confirmed', 'superseded') OR ({alias}.status = 'tentative' AND {alias}.judge_p >= ?{mp}))"
            )
        } else {
            format!(
                "({alias}.status = 'confirmed' OR ({alias}.status = 'tentative' AND {alias}.judge_p >= ?{mp}))"
            )
        }
    } else if is_point_in_time {
        format!("{alias}.status IN ('confirmed', 'superseded')")
    } else {
        format!("{alias}.status = 'confirmed'")
    }
}

/// Build parameterized SQLite `json_extract` clauses for `PropFilter` predicates
/// against any JSON column expression (e.g. `"props"`, `"t.props"`, `"e.props"`).
/// Returns `(sql_clauses_joined_with_leading_AND_or_empty, bound_json_values)`.
pub(crate) fn sqlite_prop_filters_sql(
    col: &str,
    preds: &[PropFilter],
    next_param: &mut usize,
) -> Result<(String, Vec<serde_json::Value>)> {
    if preds.is_empty() {
        return Ok((String::new(), Vec::new()));
    }
    let mut clauses: Vec<String> = Vec::with_capacity(preds.len());
    let mut binds: Vec<serde_json::Value> = Vec::new();
    let push = |next_param: &mut usize, binds: &mut Vec<serde_json::Value>, v: serde_json::Value| -> String {
        let idx = *next_param;
        *next_param += 1;
        binds.push(v);
        format!("?{idx}")
    };
    let check_scalar = |v: &serde_json::Value| -> Result<()> {
        if v.is_array() || v.is_object() {
            return Err(Error::Other(
                "PropFilter scalar predicate requires string, number, boolean, or null".into(),
            ));
        }
        Ok(())
    };
    for pred in preds {
        match pred {
            PropFilter::Eq(path, val) => {
                let jp = validate_prop_path(path)?;
                let pp = push(next_param, &mut binds, serde_json::Value::String(jp));
                if val.is_null() {
                    clauses.push(format!("json_extract({col}, {pp}) IS NULL"));
                } else {
                    check_scalar(val)?;
                    let vp = push(next_param, &mut binds, val.clone());
                    clauses.push(format!("json_extract({col}, {pp}) = {vp}"));
                }
            }
            PropFilter::Ne(path, val) => {
                let jp = validate_prop_path(path)?;
                let pp = push(next_param, &mut binds, serde_json::Value::String(jp));
                if val.is_null() {
                    clauses.push(format!("json_extract({col}, {pp}) IS NOT NULL"));
                } else {
                    check_scalar(val)?;
                    let vp = push(next_param, &mut binds, val.clone());
                    clauses.push(format!(
                        "(json_extract({col}, {pp}) IS NULL OR json_extract({col}, {pp}) <> {vp})"
                    ));
                }
            }
            PropFilter::In(path, vals) => {
                let jp = validate_prop_path(path)?;
                if vals.is_empty() {
                    clauses.push("1 = 0".to_string());
                } else {
                    let pp = push(next_param, &mut binds, serde_json::Value::String(jp));
                    let has_null = vals.iter().any(|v| v.is_null());
                    let mut phs = Vec::new();
                    for v in vals.iter().filter(|v| !v.is_null()) {
                        check_scalar(v)?;
                        phs.push(push(next_param, &mut binds, v.clone()));
                    }
                    match (has_null, phs.is_empty()) {
                        (true, true) => clauses.push(format!("json_extract({col}, {pp}) IS NULL")),
                        (true, false) => clauses.push(format!(
                            "(json_extract({col}, {pp}) IS NULL OR json_extract({col}, {pp}) IN ({}))",
                            phs.join(", ")
                        )),
                        (false, false) => clauses.push(format!(
                            "json_extract({col}, {pp}) IN ({})",
                            phs.join(", ")
                        )),
                        (false, true) => clauses.push("1 = 0".to_string()),
                    }
                }
            }
            PropFilter::NotIn(path, vals) => {
                let jp = validate_prop_path(path)?;
                if vals.is_empty() {
                    continue;
                }
                let pp = push(next_param, &mut binds, serde_json::Value::String(jp));
                let has_null = vals.iter().any(|v| v.is_null());
                let mut phs = Vec::new();
                for v in vals.iter().filter(|v| !v.is_null()) {
                    check_scalar(v)?;
                    phs.push(push(next_param, &mut binds, v.clone()));
                }
                match (has_null, phs.is_empty()) {
                    (true, true) => clauses.push(format!("json_extract({col}, {pp}) IS NOT NULL")),
                    (true, false) => clauses.push(format!(
                        "(json_extract({col}, {pp}) IS NOT NULL AND json_extract({col}, {pp}) NOT IN ({}))",
                        phs.join(", ")
                    )),
                    (false, false) => clauses.push(format!(
                        "(json_extract({col}, {pp}) IS NULL OR json_extract({col}, {pp}) NOT IN ({}))",
                        phs.join(", ")
                    )),
                    (false, true) => {}
                }
            }
            PropFilter::Gte(path, val) => {
                check_scalar(val)?;
                let jp = validate_prop_path(path)?;
                let pp = push(next_param, &mut binds, serde_json::Value::String(jp));
                let vp = push(next_param, &mut binds, val.clone());
                clauses.push(format!("json_extract({col}, {pp}) >= {vp}"));
            }
            PropFilter::Lte(path, val) => {
                check_scalar(val)?;
                let jp = validate_prop_path(path)?;
                let pp = push(next_param, &mut binds, serde_json::Value::String(jp));
                let vp = push(next_param, &mut binds, val.clone());
                clauses.push(format!("json_extract({col}, {pp}) <= {vp}"));
            }
            PropFilter::Gt(path, val) => {
                check_scalar(val)?;
                let jp = validate_prop_path(path)?;
                let pp = push(next_param, &mut binds, serde_json::Value::String(jp));
                let vp = push(next_param, &mut binds, val.clone());
                clauses.push(format!("json_extract({col}, {pp}) > {vp}"));
            }
            PropFilter::Lt(path, val) => {
                check_scalar(val)?;
                let jp = validate_prop_path(path)?;
                let pp = push(next_param, &mut binds, serde_json::Value::String(jp));
                let vp = push(next_param, &mut binds, val.clone());
                clauses.push(format!("json_extract({col}, {pp}) < {vp}"));
            }
            PropFilter::Exists(path) => {
                let jp = validate_prop_path(path)?;
                let pp = push(next_param, &mut binds, serde_json::Value::String(jp));
                clauses.push(format!("json_type({col}, {pp}) IS NOT NULL"));
            }
            PropFilter::MissingOrEq(path, val) => {
                let jp = validate_prop_path(path)?;
                let pp = push(next_param, &mut binds, serde_json::Value::String(jp));
                if val.is_null() {
                    clauses.push(format!("json_extract({col}, {pp}) IS NULL"));
                } else {
                    check_scalar(val)?;
                    let vp = push(next_param, &mut binds, val.clone());
                    clauses.push(format!(
                        "(json_extract({col}, {pp}) IS NULL OR json_extract({col}, {pp}) = {vp})"
                    ));
                }
            }
            PropFilter::MissingOrLte(path, val) => {
                check_scalar(val)?;
                let jp = validate_prop_path(path)?;
                let pp = push(next_param, &mut binds, serde_json::Value::String(jp));
                let vp = push(next_param, &mut binds, val.clone());
                clauses.push(format!(
                    "(json_extract({col}, {pp}) IS NULL OR json_extract({col}, {pp}) <= {vp})"
                ));
            }
            PropFilter::MissingOrGt(path, val) => {
                check_scalar(val)?;
                let jp = validate_prop_path(path)?;
                let pp = push(next_param, &mut binds, serde_json::Value::String(jp));
                let vp = push(next_param, &mut binds, val.clone());
                clauses.push(format!(
                    "(json_extract({col}, {pp}) IS NULL OR json_extract({col}, {pp}) > {vp})"
                ));
            }
        }
    }
    if clauses.is_empty() {
        Ok((String::new(), binds))
    } else {
        Ok((format!(" AND {}", clauses.join(" AND ")), binds))
    }
}

/// Build the verified walk query for the given options. Seeds, `via`, hops,
/// timestamp, optional `min_tentative_p`, layers, and `edge_props` become bound
/// parameters, never interpolated text. ?1 is the namespace.
///
/// Returns `(sql, last_param, has_ts, has_min_tentative_p, edge_prop_binds)`.
pub(crate) fn walk_sql(opts: &ExpandOpts) -> Result<(String, usize, bool, bool, Vec<serde_json::Value>)> {
    let n_seeds = opts.seeds.len();
    let seed_ph = placeholders_from(n_seeds, 2);
    let (table, from_col, to_col) = if opts.follow_inverses {
        ("edge_traversable", "from_id", "to_id")
    } else {
        ("edge_resolved", "src", "dst")
    };
    let is_point_in_time = opts.as_of.is_some();
    let mut param = n_seeds + 2; // next free parameter index (?1 = namespace)
    let (via_clause, via_join_bi, via_clause_bi) = match &opts.via {
        Some(ids) if !ids.is_empty() => {
            let ph = placeholders_from(ids.len(), param);
            param += ids.len();
            (
                format!(" AND t.rel_id IN ({ph})"),
                " LEFT JOIN relation_alias ra ON ra.alias_id = t.rel_id",
                format!(" AND COALESCE(ra.canonical_id, t.rel_id) IN ({ph})"),
            )
        }
        _ => (String::new(), "", String::new()),
    };
    let hops_param = param;
    param += 1;
    let has_ts = is_point_in_time || !opts.include_expired;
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
    let has_min_p = effective_min_p.is_some();
    let min_p_param = if has_min_p {
        let mp = param;
        param += 1;
        Some(mp)
    } else {
        None
    };
    let (
        seed_layer_clause,
        edge_layer_clause,
        target_layer_clause_bi_fwd,
        target_layer_clause_bi_rev,
        target_layer_clause_dir,
    ) = match &opts.layers {
        Some(ls) if !ls.is_empty() => {
            let ph = placeholders_from(ls.len(), param);
            param += ls.len();
            (
                format!(" AND layer IN ({ph})"),
                format!(" AND t.layer IN ({ph})"),
                format!(" AND EXISTS (SELECT 1 FROM node tn WHERE tn.id = COALESCE(da.canonical_id, t.dst) AND tn.deleted_at IS NULL{tn_ts_clause} AND tn.layer IN ({ph}))"),
                format!(" AND EXISTS (SELECT 1 FROM node tn WHERE tn.id = COALESCE(sa.canonical_id, t.src) AND tn.deleted_at IS NULL{tn_ts_clause} AND tn.layer IN ({ph}))"),
                format!(" AND EXISTS (SELECT 1 FROM node tn WHERE tn.id = t.{to_col} AND tn.deleted_at IS NULL{tn_ts_clause} AND tn.layer IN ({ph}))"),
            )
        }
        _ => (
            String::new(),
            String::new(),
            format!(" AND EXISTS (SELECT 1 FROM node tn WHERE tn.id = COALESCE(da.canonical_id, t.dst) AND tn.deleted_at IS NULL{tn_ts_clause})"),
            format!(" AND EXISTS (SELECT 1 FROM node tn WHERE tn.id = COALESCE(sa.canonical_id, t.src) AND tn.deleted_at IS NULL{tn_ts_clause})"),
            format!(" AND EXISTS (SELECT 1 FROM node tn WHERE tn.id = t.{to_col} AND tn.deleted_at IS NULL{tn_ts_clause})"),
        ),
    };
    let (edge_props_clause, edge_prop_binds) =
        sqlite_prop_filters_sql("t.props", &opts.edge_props, &mut param)?;
    let status = status_filter_sql("t", is_point_in_time, opts.include_proposed, min_p_param);
    let sql = if opts.bidirectional {
        // 4 indexed UNION arms over `edge` + `node_alias` (exact semantic equivalent of
        // `JOIN edge_resolved t ON (t.src = w.id OR t.dst = w.id)`), avoiding SQLite's
        // O(|walk| * |edge|) full view scan caused by `COALESCE(...)` + `OR` joins (~40x faster).
        let common_pred = format!(
            "w.depth < ?{hops_param} AND {status}{via_clause_bi}{ts_clause}{edge_layer_clause}{edge_props_clause}"
        );
        format!(
            "WITH RECURSIVE walk(id, depth) AS (
               SELECT id, 0 FROM node WHERE namespace = ?1 AND deleted_at IS NULL{seed_ts_clause} AND id IN ({seed_ph}){seed_layer_clause}
               UNION
               SELECT COALESCE(da.canonical_id, t.dst), w.depth + 1
               FROM walk w
               JOIN edge t ON t.src = w.id{via_join_bi}
               LEFT JOIN node_alias da ON da.alias_id = t.dst
               WHERE {common_pred} AND NOT EXISTS (SELECT 1 FROM node_alias sa_blk WHERE sa_blk.alias_id = t.src){target_layer_clause_bi_fwd}
               UNION
               SELECT COALESCE(sa.canonical_id, t.src), w.depth + 1
               FROM walk w
               JOIN edge t ON t.dst = w.id{via_join_bi}
               LEFT JOIN node_alias sa ON sa.alias_id = t.src
               WHERE {common_pred} AND NOT EXISTS (SELECT 1 FROM node_alias da_blk WHERE da_blk.alias_id = t.dst){target_layer_clause_bi_rev}
               UNION
               SELECT COALESCE(da.canonical_id, t.dst), w.depth + 1
               FROM walk w
               CROSS JOIN node_alias sa ON sa.canonical_id = w.id
               JOIN edge t ON t.src = sa.alias_id{via_join_bi}
               LEFT JOIN node_alias da ON da.alias_id = t.dst
               WHERE {common_pred}{target_layer_clause_bi_fwd}
               UNION
               SELECT COALESCE(sa.canonical_id, t.src), w.depth + 1
               FROM walk w
               CROSS JOIN node_alias da ON da.canonical_id = w.id
               JOIN edge t ON t.dst = da.alias_id{via_join_bi}
               LEFT JOIN node_alias sa ON sa.alias_id = t.src
               WHERE {common_pred}{target_layer_clause_bi_rev}
             )
             SELECT id, MIN(depth) AS depth FROM walk GROUP BY id ORDER BY depth, id"
        )
    } else {
        format!(
            "WITH RECURSIVE walk(id, depth) AS (
               SELECT id, 0 FROM node WHERE namespace = ?1 AND deleted_at IS NULL{seed_ts_clause} AND id IN ({seed_ph}){seed_layer_clause}
               UNION
               SELECT t.{to_col}, w.depth + 1
               FROM walk w JOIN {table} t ON t.{from_col} = w.id
               WHERE w.depth < ?{hops_param} AND {status}{via_clause}{ts_clause}{edge_layer_clause}{edge_props_clause}{target_layer_clause_dir}
             )
             SELECT id, MIN(depth) AS depth FROM walk GROUP BY id ORDER BY depth, id"
        )
    };
    Ok((sql, param - 1, has_ts, has_min_p, edge_prop_binds))
}

pub(crate) fn placeholders_from(n: usize, start: usize) -> String {
    (start..start + n).map(|i| format!("?{i}")).collect::<Vec<_>>().join(", ")
}

/// Collect the edges inside a reached node set respecting bi-temporal validity,
/// optional `min_tentative_p` threshold, optional `layers`, and optional `edge_props`.
pub(crate) fn edges_sql(
    n_ids: usize,
    is_point_in_time: bool,
    include_proposed: bool,
    has_ts: bool,
    has_min_tentative_p: bool,
    n_layers: usize,
    edge_props: &[PropFilter],
) -> Result<(String, Vec<serde_json::Value>)> {
    let ph = placeholders_from(n_ids, 1);
    let mut param = n_ids + 1;
    let ts_clause = if has_ts {
        let ts_param = param;
        param += 1;
        format!(
            " AND (e.valid_from IS NULL OR e.valid_from <= ?{ts_param}) AND (e.valid_until IS NULL OR e.valid_until > ?{ts_param})"
        )
    } else {
        String::new()
    };
    let min_p_param = if !include_proposed && has_min_tentative_p {
        let mp = param;
        param += 1;
        Some(mp)
    } else {
        None
    };
    let layer_clause = if n_layers > 0 {
        let lph = placeholders_from(n_layers, param);
        param += n_layers;
        format!(" AND e.layer IN ({lph})")
    } else {
        String::new()
    };
    let (edge_props_clause, edge_prop_binds) =
        sqlite_prop_filters_sql("e.props", edge_props, &mut param)?;
    let status = status_filter_sql("e", is_point_in_time, include_proposed, min_p_param);
    Ok((
        format!(
            "SELECT e.id, e.src, e.dst, e.rel_id,
                    e.weight, e.judge_p, e.status,
                    (julianday('now') - julianday(e.created_at)) AS age_days,
                    e.valid_from, e.valid_until,
                    (SELECT COUNT(DISTINCT ev.source_id) FROM edge_evidence ev WHERE ev.edge_id = e.id) AS source_count,
                    e.layer, e.props
             FROM edge_resolved e
             WHERE e.src IN ({ph}) AND e.dst IN ({ph})
               AND (e.src <> e.dst OR e.raw_src = e.raw_dst)
               AND {status}{ts_clause}{layer_clause}{edge_props_clause}"
        ),
        edge_prop_binds,
    ))
}

/// Options for HippoRAG-inspired Personalized PageRank (PPR) with Node Specificity
/// over Epistia's verified knowledge graph.
#[derive(Debug, Clone)]
pub struct PprOpts {
    pub seeds: Vec<String>,
    /// Damping factor `d` in `(0, 1)` (default `0.50`, matching HippoRAG).
    pub damping: f64,
    /// Power-iteration cap (early-stops once L1 delta < 1e-6; default `25`).
    pub iterations: usize,
    /// Maximum ranked nodes returned (default `25`).
    pub top_k: usize,
    /// Modulate seed weights by local Node Specificity `s_i = 1 / max(1, |P_i|)`
    /// so rare/specific entities outweigh generic hubs (default `true`).
    pub use_specificity: bool,
    /// Traverse confirmed edges in both directions (default `true`).
    pub bidirectional: bool,
    /// Include ALL `proposed` edges in addition to `confirmed` (default `false`).
    pub include_proposed: bool,
    /// Optional lower bound on `judge_p` for `proposed` edges to participate as
    /// `tentative` with damped weight `p²`.
    pub min_tentative_p: Option<f32>,
    /// Explicitly restrict PPR to `confirmed` edges only, overriding DB defaults.
    pub strict_confirmed: bool,
    /// Optional point-in-time ISO-8601 timestamp (`as_of`) for bi-temporal PPR traversal.
    pub as_of: Option<String>,
    /// Optional transaction/system-time ISO-8601 timestamp (`known_at`, Schema v10).
    pub known_at: Option<String>,
    /// Optional overlay layer filter (`None` = all layers in namespace).
    pub layers: Option<Vec<String>>,
}

impl PprOpts {
    pub fn from(seeds: &[impl AsRef<str>]) -> Self {
        Self {
            seeds: seeds.iter().map(|s| s.as_ref().to_string()).collect(),
            damping: 0.50,
            iterations: 25,
            top_k: 25,
            use_specificity: true,
            bidirectional: true,
            include_proposed: false,
            min_tentative_p: None,
            strict_confirmed: false,
            as_of: None,
            known_at: None,
            layers: None,
        }
    }

    pub fn damping(mut self, damping: f64) -> Self {
        self.damping = damping.clamp(0.05, 0.95);
        self
    }

    pub fn iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations.clamp(1, 200);
        self
    }

    pub fn top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k.max(1);
        self
    }

    pub fn use_specificity(mut self, yes: bool) -> Self {
        self.use_specificity = yes;
        self
    }

    pub fn bidirectional(mut self, yes: bool) -> Self {
        self.bidirectional = yes;
        self
    }

    pub fn include_proposed(mut self, yes: bool) -> Self {
        self.include_proposed = yes;
        self
    }

    pub fn min_tentative_p(mut self, p: Option<f32>) -> Self {
        self.min_tentative_p = p;
        if p.is_some() {
            self.strict_confirmed = false;
        }
        self
    }

    pub fn strict_confirmed(mut self, yes: bool) -> Self {
        self.strict_confirmed = yes;
        if yes {
            self.min_tentative_p = None;
        }
        self
    }

    pub fn as_of(mut self, ts: impl Into<String>) -> Self {
        self.as_of = Some(ts.into());
        self
    }

    pub fn as_of_opt(mut self, ts: Option<String>) -> Self {
        self.as_of = ts;
        self
    }

    pub fn known_at(mut self, ts: impl Into<String>) -> Self {
        self.known_at = Some(ts.into());
        self
    }

    pub fn known_at_opt(mut self, ts: Option<String>) -> Self {
        self.known_at = ts;
        self
    }

    pub fn layers(mut self, layers: &[impl AsRef<str>]) -> Self {
        self.layers = Some(layers.iter().map(|s| s.as_ref().to_string()).collect());
        self
    }

    pub fn layers_opt(mut self, layers: Option<Vec<String>>) -> Self {
        self.layers = layers;
        self
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PprHit {
    pub id: String,
    pub label: String,
    pub kind: String,
    pub score: f64,
    pub specificity: f64,
    pub is_seed: bool,
}

#[derive(Debug, Clone, Default)]
pub struct PprResult {
    pub hits: Vec<PprHit>,
    pub subgraph: Subgraph,
}

/// Pure in-memory Personalized PageRank over `(src, dst, weight)` edges.
/// Returns `(node_id, ppr_score, specificity)` sorted by score descending.
pub(crate) fn run_ppr(
    seeds: &[String],
    edges: &[(String, String, f64)],
    source_counts: &std::collections::HashMap<String, usize>,
    opts: &PprOpts,
) -> Vec<(String, f64, f64)> {
    use std::collections::HashMap;

    if seeds.is_empty() {
        return Vec::new();
    }

    // Assign compact integer indices to all participating nodes.
    let mut id_to_idx: HashMap<String, usize> = HashMap::new();
    let mut idx_to_id: Vec<String> = Vec::new();
    let mut intern = |id: &str| -> usize {
        if let Some(&i) = id_to_idx.get(id) {
            return i;
        }
        let i = idx_to_id.len();
        id_to_idx.insert(id.to_string(), i);
        idx_to_id.push(id.to_string());
        i
    };

    let mut seed_indices: Vec<usize> = Vec::new();
    let mut seed_seen = std::collections::HashSet::new();
    for s in seeds {
        let i = intern(s);
        if seed_seen.insert(i) {
            seed_indices.push(i);
        }
    }
    for (src, dst, _) in edges {
        intern(src);
        intern(dst);
    }

    let n = idx_to_id.len();
    if n == 0 {
        return Vec::new();
    }

    // Build weighted outgoing adjacency list.
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut out_sum: Vec<f64> = vec![0.0; n];
    for (src, dst, raw_w) in edges {
        let u = id_to_idx[src];
        let v = id_to_idx[dst];
        if u == v {
            continue;
        }
        let w = raw_w.clamp(0.05, 1.0);
        adj[u].push((v, w));
        out_sum[u] += w;
        if opts.bidirectional {
            adj[v].push((u, w));
            out_sum[v] += w;
        }
    }

    // Local Node Specificity: s_i = 1 / max(1, |P_i|) where |P_i| is the number
    // of distinct sources mentioning node i (falls back to 1 when unmentioned).
    let specs: Vec<f64> = idx_to_id
        .iter()
        .map(|id| {
            let cnt = source_counts.get(id).copied().unwrap_or(1).max(1);
            1.0 / (cnt as f64)
        })
        .collect();

    // Personalized restart distribution π_0 over seed nodes, modulated by Node Specificity.
    let mut pi0: Vec<f64> = vec![0.0; n];
    let mut seed_weight_sum = 0.0;
    for &si in &seed_indices {
        let w = if opts.use_specificity { specs[si] } else { 1.0 };
        pi0[si] = w;
        seed_weight_sum += w;
    }
    if seed_weight_sum <= 0.0 {
        return Vec::new();
    }
    for x in &mut pi0 {
        *x /= seed_weight_sum;
    }

    let d = opts.damping.clamp(0.05, 0.95);
    let mut pi = pi0.clone();
    let mut next = vec![0.0; n];

    for _ in 0..opts.iterations.max(1) {
        next.fill(0.0);
        let mut dangling_mass = 0.0;
        for u in 0..n {
            let p_u = pi[u];
            if p_u == 0.0 {
                continue;
            }
            if out_sum[u] <= 0.0 {
                dangling_mass += p_u;
            } else {
                let scale = d * p_u / out_sum[u];
                for &(v, w) in &adj[u] {
                    next[v] += scale * w;
                }
            }
        }
        let teleport = (1.0 - d) + d * dangling_mass;
        let mut l1 = 0.0;
        for i in 0..n {
            next[i] += teleport * pi0[i];
            l1 += (next[i] - pi[i]).abs();
        }
        std::mem::swap(&mut pi, &mut next);
        if l1 < 1e-6 {
            break;
        }
    }

    let mut ranked: Vec<(String, f64, f64)> = idx_to_id
        .into_iter()
        .enumerate()
        .filter(|&(i, _)| pi[i] > 0.0)
        .map(|(i, id)| (id, pi[i], specs[i]))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(opts.top_k);
    ranked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decay_default_is_confidence_only() {
        let d = Decay::default();
        assert_eq!(d.score(0.5, Some(0.9), 1000.0), 0.9);
        assert_eq!(d.score(0.5, None, 1000.0), 0.5);
    }

    #[test]
    fn decay_half_life() {
        let d = Decay { half_life_days: Some(30.0) };
        assert!((d.score(1.0, None, 30.0) - 0.5).abs() < 1e-9);
        assert!((d.score(1.0, None, 60.0) - 0.25).abs() < 1e-9);
        assert_eq!(d.score(1.0, None, 0.0), 1.0);
    }

    #[test]
    fn walk_sql_shape() {
        let o = ExpandOpts::from(&["a", "b"]).hops(3).via(&["r1"]);
        let (sql, last, has_ts, has_min_p, binds) = walk_sql(&o).unwrap();
        assert!(has_ts);
        assert!(!has_min_p);
        assert!(binds.is_empty());
        assert!(sql.contains("namespace = ?1"));
        assert!(sql.contains("IN (?2, ?3)"));
        assert!(sql.contains("edge_resolved"));
        assert!(sql.contains("w.depth < ?5"));
        assert!(sql.contains("t.rel_id IN (?4)"));
        assert!(sql.contains("t.valid_from <= ?6"));
        assert_eq!(last, 6);
        let o2 = o
            .follow_inverses(true)
            .min_tentative_p(Some(0.50))
            .edge_prop(PropFilter::Eq("dataset".into(), serde_json::json!("SciFact")));
        let (sql2, last2, _, has_min_p2, binds2) = walk_sql(&o2).unwrap();
        assert!(has_min_p2);
        assert_eq!(last2, 9);
        assert_eq!(binds2.len(), 2);
        assert!(sql2.contains("edge_traversable"));
        assert!(sql2.contains("t.from_id = w.id"));
        assert!(sql2.contains("t.judge_p >= ?7"));
        assert!(sql2.contains("json_extract(t.props, ?8) = ?9"));
    }
}
