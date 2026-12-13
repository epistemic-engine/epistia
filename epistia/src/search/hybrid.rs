//! Hybrid and semantic-only queries.
//!
//! `HYBRID` is verbatim from `Epistia Core.md` §7 (v0.12): the text arm is
//! namespace-prefiltered BEFORE ranking/limit, the vec arm uses the vec0
//! partition key. Integration-tested against real vec0 in `tests/vec0.rs`.
//!
//! Parameters: ?1 = FTS match expr, ?2 = query vector (JSON), ?3 = namespace,
//! ?4 = limit, ?5 = kind filter (NULL = all).

pub const HYBRID: &str = include_str!("hybrid.sql");

/// Semantic-only arm: same parameter positions, no text arm. A keyword
/// lookup should never pay for an embedding round-trip, and a semantic
/// lookup should never pay for FTS — both arms are usable alone (§7).
pub const SEMANTIC: &str = "
WITH vec_raw AS (
  SELECT COALESCE(na.canonical_id, n.id) AS cid, MIN(v.distance) AS best_dist
  FROM (
    SELECT rowid, distance
    FROM node_vec
    WHERE embedding MATCH ?2 AND k = 100 AND namespace = ?3
  ) v
  JOIN node n ON n.rowid = v.rowid
  LEFT JOIN node_alias na ON na.alias_id = n.id
  JOIN node cn ON cn.id = COALESCE(na.canonical_id, n.id)
  WHERE n.namespace = ?3 AND n.deleted_at IS NULL AND cn.deleted_at IS NULL
    AND ((?5 IS NULL AND cn.kind NOT IN ('relation', 'label', 'summary')) OR cn.kind = ?5)
  GROUP BY cid
),
vec_hits AS (
  SELECT cid, ROW_NUMBER() OVER (ORDER BY best_dist ASC, cid ASC) AS rk
  FROM vec_raw
  ORDER BY best_dist ASC, cid ASC
  LIMIT 100
)
SELECT cn.id, cn.label, cn.kind, 1.0/(60 + v.rk) AS rrf, 0 AS via_text, 1 AS via_vec
FROM node cn
JOIN vec_hits v ON v.cid = cn.id
WHERE cn.namespace = ?3 AND cn.deleted_at IS NULL
  AND ((?5 IS NULL AND cn.kind NOT IN ('relation', 'label', 'summary')) OR cn.kind = ?5)
ORDER BY rrf DESC LIMIT ?4;
";
