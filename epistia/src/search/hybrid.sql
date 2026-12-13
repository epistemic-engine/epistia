WITH fts_raw AS MATERIALIZED (
  -- Resolve aliases to active canonical nodes; materialize FTS5 bm25() before GROUP BY.
  SELECT COALESCE(na.canonical_id, n.id) AS cid, bm25(node_fts) AS score
  FROM node_fts f
  JOIN node n ON n.rowid = f.rowid
  LEFT JOIN node_alias na ON na.alias_id = n.id
  JOIN node cn ON cn.id = COALESCE(na.canonical_id, n.id)
  WHERE node_fts MATCH ?1 AND n.namespace = ?3 AND n.deleted_at IS NULL AND cn.deleted_at IS NULL
    AND ((?5 IS NULL AND cn.kind NOT IN ('relation', 'label', 'summary')) OR cn.kind = ?5)
),
text_raw AS (
  SELECT cid, MIN(score) AS best_score
  FROM fts_raw
  GROUP BY cid
),
text_hits AS (
  SELECT cid, ROW_NUMBER() OVER (ORDER BY best_score ASC, cid ASC) AS rk
  FROM text_raw
  ORDER BY best_score ASC, cid ASC
  LIMIT 100
),
vec_raw AS (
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
),
fused AS (
  SELECT cn.id, cn.label, cn.kind,
         COALESCE(1.0/(60 + t.rk), 0) + COALESCE(1.0/(60 + v.rk), 0) AS rrf,
         (t.cid IS NOT NULL) AS via_text, (v.cid IS NOT NULL) AS via_vec
  FROM node cn
  LEFT JOIN text_hits t ON t.cid = cn.id
  LEFT JOIN vec_hits  v ON v.cid = cn.id
  WHERE cn.namespace = ?3 AND cn.deleted_at IS NULL AND (t.cid IS NOT NULL OR v.cid IS NOT NULL)
    AND ((?5 IS NULL AND cn.kind NOT IN ('relation', 'label', 'summary')) OR cn.kind = ?5)
)
SELECT * FROM fused ORDER BY rrf DESC LIMIT ?4;   -- ?4 <= max_choice (26 measured)
