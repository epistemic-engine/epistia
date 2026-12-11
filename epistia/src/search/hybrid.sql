WITH text_hits AS (
  -- namespace (and default metanode exclusion) are filtered BEFORE ranking/limit:
  -- FTS5 spans all namespaces and kinds, so unfiltered top-100 could be filled by
  -- other projects or relation/label prose, starving content recall.
  SELECT f.rowid, ROW_NUMBER() OVER (ORDER BY bm25(node_fts)) AS rk
  FROM node_fts f JOIN node n ON n.rowid = f.rowid
  WHERE node_fts MATCH ?1 AND n.namespace = ?3 AND n.deleted_at IS NULL
    AND ((?5 IS NULL AND n.kind NOT IN ('relation', 'label', 'summary')) OR n.kind = ?5)
  LIMIT 100
),
vec_hits AS (
  SELECT rowid, ROW_NUMBER() OVER (ORDER BY distance) AS rk
  FROM node_vec
  WHERE embedding MATCH ?2 AND k = 100 AND namespace = ?3
),
fused AS (
  SELECT n.id, n.label, n.kind,
         COALESCE(1.0/(60 + t.rk), 0) + COALESCE(1.0/(60 + v.rk), 0) AS rrf,
         (t.rowid IS NOT NULL) AS via_text, (v.rowid IS NOT NULL) AS via_vec
  FROM node n
  LEFT JOIN text_hits t ON t.rowid = n.rowid
  LEFT JOIN vec_hits  v ON v.rowid = n.rowid
  WHERE n.namespace = ?3 AND n.deleted_at IS NULL AND (t.rowid IS NOT NULL OR v.rowid IS NOT NULL)
    AND ((?5 IS NULL AND n.kind NOT IN ('relation', 'label', 'summary')) OR n.kind = ?5)
)
SELECT * FROM fused ORDER BY rrf DESC LIMIT ?4;   -- ?4 <= max_choice (26 measured)
