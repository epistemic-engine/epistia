//! Deterministic, 0-LLM CSV/TSV structured ingest parser.
//!
//! Handles real-world statistical/spreadsheet exports cleanly:
//! - Strips UTF-8 BOM
//! - Auto-detects delimiter (`;`, `,`, `\t`) with RFC-4180 quote awareness
//! - Separates preamble metadata lines and trailing footnote lines (`Bron: ...`, `* ...`)
//! - Detects European (`88,5`, `1.234,56`) vs ISO/US (`88.5`, `1,234.56`) decimals per column
//!   and preserves provisional markers (`2026*` -> `provisional: true, footnote_marker: "*"`)
//! - Smart granularity: `dataset` root + auto-grouped `record_group` nodes (2..=50 unique values),
//!   individual `record` nodes (<= `max_graph_records`), or `AppStore` table overflow (> `max_graph_records`).

use std::collections::{BTreeMap, HashMap, HashSet};

use epistia::{EdgeStatus, SourceVersionInput, VersionedEdgeSpec, VersionedNodeSpec};
use serde_json::{json, Map, Value};

use super::{
    make_slug, stable_short_hash, ParsedStructuredPayload, StructuredFormat, StructuredIngestOpts,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumberLocale {
    European,
    Standard,
}

#[derive(Debug, Clone)]
pub(crate) struct TabularInput {
    pub format: StructuredFormat,
    pub delimiter: Option<char>,
    pub columns: Vec<String>,
    pub rows: Vec<Map<String, Value>>,
    pub preamble: Vec<String>,
    pub footnotes: Vec<String>,
    pub json_paths: bool,
}

pub(crate) fn parse_csv_to_version(
    payload: &str,
    format: StructuredFormat,
    opts: &StructuredIngestOpts,
    effective_at: &str,
) -> Result<ParsedStructuredPayload, String> {
    let cleaned = payload.strip_prefix('\u{feff}').unwrap_or(payload);
    let delimiter = match format {
        StructuredFormat::Tsv => '\t',
        _ => detect_csv_delimiter(cleaned),
    };

    // Pass 1: parse all raw rows via RFC-4180 reader with flexible column counts so
    // single-cell title/preamble and trailing footnote lines never fail the parser.
    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(delimiter as u8)
        .has_headers(false)
        .flexible(true)
        .from_reader(cleaned.as_bytes());

    let mut raw_rows: Vec<Vec<String>> = Vec::new();
    for rec in rdr.records() {
        let rec = rec.map_err(|e| format!("CSV parse error: {e}"))?;
        let cols: Vec<String> = rec.iter().map(|c| c.trim().to_string()).collect();
        if cols.iter().all(|c| c.is_empty()) {
            continue;
        }
        raw_rows.push(cols);
    }

    if raw_rows.is_empty() {
        return Err("CSV payload contains no non-empty rows".into());
    }

    // Determine dominant table width (most frequent column count >= 2)
    let mut width_counts: HashMap<usize, usize> = HashMap::new();
    for r in &raw_rows {
        let filled = r.iter().filter(|c| !c.is_empty()).count();
        if r.len() >= 2 && filled >= 2 {
            *width_counts.entry(r.len()).or_insert(0) += 1;
        }
    }
    let table_width = width_counts
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
        .map(|(w, _)| w)
        .unwrap_or_else(|| raw_rows[0].len());

    // Split leading preamble lines (single filled cell before the header row)
    let mut header_idx = 0usize;
    let mut preamble: Vec<String> = Vec::new();
    while header_idx < raw_rows.len() {
        let r = &raw_rows[header_idx];
        let filled: Vec<&str> = r
            .iter()
            .map(String::as_str)
            .filter(|c| !c.is_empty())
            .collect();
        if r.len() >= table_width && filled.len() >= 2.min(table_width) {
            break;
        }
        if !filled.is_empty() {
            preamble.push(filled.join(" — "));
        }
        header_idx += 1;
    }
    if header_idx >= raw_rows.len() {
        header_idx = 0;
        preamble.clear();
    }

    // Split trailing footnote lines (single filled cell or explicit footnote markers after table body)
    let mut data_end = raw_rows.len();
    let mut footnotes_rev: Vec<String> = Vec::new();
    while data_end > header_idx + 1 {
        let r = &raw_rows[data_end - 1];
        let filled: Vec<&str> = r
            .iter()
            .map(String::as_str)
            .filter(|c| !c.is_empty())
            .collect();
        let is_single_cell = filled.len() == 1 && table_width >= 2;
        let starts_footnote = filled.first().is_some_and(|s| is_footnote_text(s));
        if is_single_cell || (starts_footnote && filled.len() < table_width) {
            footnotes_rev.push(filled.join(" "));
            data_end -= 1;
        } else {
            break;
        }
    }
    footnotes_rev.reverse();
    let footnotes = footnotes_rev;

    // Normalize unique column header names
    let raw_headers = &raw_rows[header_idx];
    let mut columns: Vec<String> = Vec::with_capacity(table_width);
    let mut seen_cols: HashMap<String, usize> = HashMap::new();
    for idx in 0..table_width {
        let base = raw_headers
            .get(idx)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| format!("column_{}", idx + 1));
        let count = seen_cols.entry(base.clone()).or_insert(0);
        *count += 1;
        if *count == 1 {
            columns.push(base);
        } else {
            columns.push(format!("{base}_{count}"));
        }
    }

    let data_rows = &raw_rows[header_idx + 1..data_end];

    // Detect per-column number locale (European vs Standard)
    let col_locales: Vec<NumberLocale> = (0..columns.len())
        .map(|ci| detect_column_number_locale(data_rows, ci))
        .collect();

    // Parse typed JSON objects for every data row
    let mut typed_rows: Vec<Map<String, Value>> = Vec::with_capacity(data_rows.len());
    for r in data_rows {
        let mut obj = Map::new();
        let mut row_markers: Vec<String> = Vec::new();
        let mut row_provisional = false;
        for (ci, col_name) in columns.iter().enumerate() {
            let raw_cell = r.get(ci).map(String::as_str).unwrap_or("").trim();
            let (val, marker) = parse_typed_cell(raw_cell, col_locales[ci]);
            if let Some(m) = marker {
                row_provisional = true;
                if !row_markers.contains(&m) {
                    row_markers.push(m);
                }
                obj.insert(format!("{col_name}__raw"), Value::String(raw_cell.to_string()));
            }
            obj.insert(col_name.clone(), val);
        }
        if row_provisional {
            obj.insert("provisional".to_string(), Value::Bool(true));
            if let Some(first_m) = row_markers.first() {
                obj.insert("footnote_marker".to_string(), Value::String(first_m.clone()));
            }
        }
        typed_rows.push(obj);
    }

    build_tabular_version(
        payload,
        TabularInput {
            format,
            delimiter: Some(delimiter),
            columns,
            rows: typed_rows,
            preamble,
            footnotes,
            json_paths: false,
        },
        opts,
        effective_at,
    )
}

/// Shared tabular-to-graph builder used by BOTH CSV/TSV and flat JSON arrays-of-objects.
pub(crate) fn build_tabular_version(
    payload: &str,
    table: TabularInput,
    opts: &StructuredIngestOpts,
    effective_at: &str,
) -> Result<ParsedStructuredPayload, String> {
    let uri = opts.source_uri.trim();
    let uri_hash = stable_short_hash(uri);
    let title = opts
        .title
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| table.preamble.first().cloned())
        .unwrap_or_else(|| {
            uri.rsplit('/')
                .next()
                .filter(|s| !s.is_empty())
                .unwrap_or("dataset")
                .to_string()
        });

    let row_count = table.rows.len();
    let max_records = opts.max_graph_records.max(1);

    // Pick grouping column (explicit override or auto-detected dimension column with 2..=50 groups)
    let group_col = opts
        .group_by_column
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && table.columns.iter().any(|c| c == s))
        .map(String::from)
        .or_else(|| auto_detect_group_column(&table.columns, &table.rows));

    let root_slug = make_slug(&format!("ds-{uri_hash}"));
    let mut nodes: Vec<VersionedNodeSpec> = Vec::new();
    let mut edges: Vec<VersionedEdgeSpec> = Vec::new();
    let mut stored_in_app_table = false;
    let mut grouped_by: Option<String> = None;
    let mut app_table_payload: Option<Value> = None;

    // Group rows when a valid dimension column is present
    type GroupedRows<'a> = BTreeMap<String, Vec<(usize, &'a Map<String, Value>)>>;
    let grouped_map: Option<GroupedRows<'_>> =
        group_col.as_ref().map(|col| {
            let mut m: GroupedRows<'_> = BTreeMap::new();
            for (idx, row) in table.rows.iter().enumerate() {
                let key = row
                    .get(col)
                    .and_then(value_as_group_label)
                    .unwrap_or_else(|| "(empty)".to_string());
                m.entry(key).or_default().push((idx, row));
            }
            m
        });

    let format_str = table.format.as_str();
    let footnotes_text = if table.footnotes.is_empty() {
        String::new()
    } else {
        format!("\nFootnotes: {}", table.footnotes.join(" | "))
    };
    let preamble_text = if table.preamble.is_empty() {
        String::new()
    } else {
        format!("\nPreamble: {}", table.preamble.join(" | "))
    };

    if let Some(groups) = grouped_map {
        if groups.len() <= max_records {
            grouped_by = group_col.clone();
            let group_key = group_col.as_deref().unwrap_or("group");
            let group_names: Vec<String> = groups.keys().cloned().collect();
            let root_body = format!(
                "{title} ({format_str} dataset, {row_count} rows across {} groups by '{group_key}').\nColumns: {}.\nGroups: {}.{}{}",
                groups.len(),
                table.columns.join(", "),
                group_names.join(", "),
                preamble_text,
                footnotes_text
            );
            let mut root_props = json!({
                "format": format_str,
                "content_class": "tabular",
                "columns": table.columns,
                "row_count": row_count,
                "grouped_by": group_key,
                "group_count": groups.len(),
                "groups": group_names,
                "footnotes": table.footnotes,
                "preamble": table.preamble,
                "stored_in_app_table": false,
            });
            if let Some(d) = table.delimiter {
                root_props["delimiter"] = Value::String(d.to_string());
            }
            nodes.push(VersionedNodeSpec {
                slug: root_slug.clone(),
                kind: "dataset".into(),
                label: title.clone(),
                body: root_body,
                props: Some(root_props),
                char_start: Some(0),
                char_end: Some(payload.len().min(600) as i64),
            });

            for (gval, grows) in groups {
                let ghash = stable_short_hash(&format!("{uri_hash}:{group_key}:{gval}"));
                let gslug = make_slug(&format!("grp-{uri_hash}-{ghash}"));
                let g_label = format!("{title} — {gval}");
                let preview_lines: Vec<String> = grows
                    .iter()
                    .take(12)
                    .map(|(_, row)| format_compact_row(&table.columns, row, Some(group_key)))
                    .collect();
                let more = if grows.len() > 12 {
                    format!("\n... (+{} more rows)", grows.len() - 12)
                } else {
                    String::new()
                };
                let g_body = format!(
                    "{g_label} ({} rows in dataset '{title}'):\n{}{}{}",
                    grows.len(),
                    preview_lines.join("\n"),
                    more,
                    footnotes_text
                );
                let rows_json: Vec<Value> = grows
                    .iter()
                    .map(|(idx, row)| {
                        let mut m = (*row).clone();
                        if table.json_paths {
                            m.insert("json_path".into(), Value::String(format!("$[{idx}]")));
                        }
                        Value::Object(m)
                    })
                    .collect();
                nodes.push(VersionedNodeSpec {
                    slug: gslug.clone(),
                    kind: "record_group".into(),
                    label: g_label,
                    body: g_body,
                    props: Some(json!({
                        "format": format_str,
                        "content_class": "tabular",
                        "group_key": group_key,
                        "group_value": gval,
                        "row_count": grows.len(),
                        "rows": rows_json,
                        "footnotes": table.footnotes,
                    })),
                    char_start: None,
                    char_end: None,
                });
                edges.push(VersionedEdgeSpec {
                    src_slug: gslug,
                    rel_label: "part_of".into(),
                    rel_body: Some("Record group belongs to parent structured dataset.".into()),
                    dst_slug: root_slug.clone(),
                    status: EdgeStatus::Confirmed,
                    section: Some(gval),
                    quote: None,
                    note: None,
                    props: None,
                });
            }
        } else {
            stored_in_app_table = true;
        }
    } else if row_count <= max_records {
        // Small ungrouped table: 1 record node per row
        let root_body = format!(
            "{title} ({format_str} dataset, {row_count} rows).\nColumns: {}.{}{}",
            table.columns.join(", "),
            preamble_text,
            footnotes_text
        );
        let mut root_props = json!({
            "format": format_str,
            "content_class": "tabular",
            "columns": table.columns,
            "row_count": row_count,
            "footnotes": table.footnotes,
            "preamble": table.preamble,
            "stored_in_app_table": false,
        });
        if let Some(d) = table.delimiter {
            root_props["delimiter"] = Value::String(d.to_string());
        }
        nodes.push(VersionedNodeSpec {
            slug: root_slug.clone(),
            kind: "dataset".into(),
            label: title.clone(),
            body: root_body,
            props: Some(root_props),
            char_start: Some(0),
            char_end: Some(payload.len().min(600) as i64),
        });

        for (idx, row) in table.rows.iter().enumerate() {
            let rslug = make_slug(&format!("rec-{uri_hash}-{}", idx + 1));
            let first_val = table
                .columns
                .first()
                .and_then(|c| row.get(c))
                .and_then(value_as_group_label)
                .unwrap_or_else(|| format!("row {}", idx + 1));
            let rlabel = format!("{title} — {first_val} (#{})", idx + 1);
            let rbody = format!(
                "{}: {}{}",
                rlabel,
                format_compact_row(&table.columns, row, None),
                footnotes_text
            );
            let mut rprops = row.clone();
            rprops.insert("row_index".into(), json!(idx));
            rprops.insert("content_class".into(), json!("tabular"));
            if table.json_paths {
                rprops.insert("json_path".into(), Value::String(format!("$[{idx}]")));
            }
            nodes.push(VersionedNodeSpec {
                slug: rslug.clone(),
                kind: "record".into(),
                label: rlabel,
                body: rbody,
                props: Some(Value::Object(rprops)),
                char_start: None,
                char_end: None,
            });
            edges.push(VersionedEdgeSpec {
                src_slug: rslug,
                rel_label: "part_of".into(),
                rel_body: Some("Record belongs to parent structured dataset.".into()),
                dst_slug: root_slug.clone(),
                status: EdgeStatus::Confirmed,
                section: Some(format!("row_{}", idx + 1)),
                quote: None,
                note: None,
                props: None,
            });
        }
    } else {
        stored_in_app_table = true;
    }

    // Large table overflow (> max_graph_records): keep ONLY root dataset node in graph
    // and store full typed rows in `epistia::app` (`doc_kind = "structured_table"`).
    if stored_in_app_table {
        let sample_lines: Vec<String> = table
            .rows
            .iter()
            .take(5)
            .map(|r| format_compact_row(&table.columns, r, None))
            .collect();
        let root_body = format!(
            "{title} ({format_str} dataset, {row_count} rows — full typed table stored in AppStore).\nColumns: {}.\nSample rows:\n{}{}{}",
            table.columns.join(", "),
            sample_lines.join("\n"),
            preamble_text,
            footnotes_text
        );
        let mut root_props = json!({
            "format": format_str,
            "content_class": "tabular",
            "columns": table.columns,
            "row_count": row_count,
            "footnotes": table.footnotes,
            "preamble": table.preamble,
            "stored_in_app_table": true,
            "app_doc_kind": "structured_table",
        });
        if let Some(d) = table.delimiter {
            root_props["delimiter"] = Value::String(d.to_string());
        }
        nodes.push(VersionedNodeSpec {
            slug: root_slug.clone(),
            kind: "dataset".into(),
            label: title.clone(),
            body: root_body,
            props: Some(root_props),
            char_start: Some(0),
            char_end: Some(payload.len().min(600) as i64),
        });
        app_table_payload = Some(json!({
            "source_uri": uri,
            "title": title,
            "format": format_str,
            "columns": table.columns,
            "row_count": row_count,
            "preamble": table.preamble,
            "footnotes": table.footnotes,
            "rows": table.rows,
        }));
    }

    Ok(ParsedStructuredPayload {
        version_input: SourceVersionInput {
            source_uri: uri.to_string(),
            mime: Some(table.format.mime().to_string()),
            payload: payload.to_string(),
            effective_at: effective_at.to_string(),
            layer: opts.layer.clone(),
            nodes,
            edges,
        },
        root_slug,
        row_count,
        grouped_by,
        stored_in_app_table,
        app_table_payload,
        content_class: "tabular".to_string(),
        footnotes: table.footnotes,
        preamble: table.preamble,
    })
}

pub(crate) fn detect_csv_delimiter(text: &str) -> char {
    let candidates = [';', ',', '\t'];
    let sample_lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(25)
        .collect();

    let mut best_delim = ',';
    let mut best_score = 0usize;

    for delim in candidates {
        let mut counts: HashMap<usize, usize> = HashMap::new();
        for line in &sample_lines {
            let cols = count_delim_outside_quotes(line, delim) + 1;
            if cols >= 2 {
                *counts.entry(cols).or_insert(0) += 1;
            }
        }
        // Score = dominant consistent row count * column count (favors multi-column consistency)
        let score = counts
            .into_iter()
            .map(|(cols, freq)| freq * freq * cols)
            .max()
            .unwrap_or(0);
        if score > best_score {
            best_score = score;
            best_delim = delim;
        }
    }
    best_delim
}

fn count_delim_outside_quotes(line: &str, delim: char) -> usize {
    let mut in_quotes = false;
    let mut count = 0usize;
    for ch in line.chars() {
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if ch == delim && !in_quotes {
            count += 1;
        }
    }
    count
}

fn is_footnote_text(s: &str) -> bool {
    let low = s.trim().to_ascii_lowercase();
    low.starts_with('*')
        || low.starts_with("bron:")
        || low.starts_with("source:")
        || low.starts_with("note:")
        || low.starts_with("opmerking:")
        || low.starts_with("toelichting:")
        || low.starts_with("voetnoot:")
        || low.starts_with("©")
}

fn detect_column_number_locale(rows: &[Vec<String>], col_idx: usize) -> NumberLocale {
    let mut eu_votes = 0usize;
    let mut std_votes = 0usize;
    for r in rows.iter().take(100) {
        let Some(raw) = r.get(col_idx) else {
            continue;
        };
        let (core, _) = strip_trailing_marker(raw.trim());
        if is_european_decimal(core) {
            eu_votes += 1;
        } else if is_standard_decimal(core) {
            std_votes += 1;
        }
    }
    if eu_votes > std_votes {
        NumberLocale::European
    } else {
        NumberLocale::Standard
    }
}

fn strip_trailing_marker(s: &str) -> (&str, Option<String>) {
    let trimmed = s.trim();
    if let Some(core) = trimmed.strip_suffix("**") {
        return (core.trim(), Some("**".into()));
    }
    if let Some(core) = trimmed.strip_suffix('*') {
        return (core.trim(), Some("*".into()));
    }
    if let Some(core) = trimmed.strip_suffix('†') {
        return (core.trim(), Some("†".into()));
    }
    (trimmed, None)
}

fn is_european_decimal(s: &str) -> bool {
    let t = s.strip_prefix('-').or_else(|| s.strip_prefix('+')).unwrap_or(s);
    if t.is_empty() || !t.contains(',') {
        return false;
    }
    // Pattern: `88,5` or `1.234,56` (comma decimal, optional dot thousands)
    let parts: Vec<&str> = t.split(',').collect();
    if parts.len() != 2 || parts[1].is_empty() || !parts[1].chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    let int_part = parts[0];
    if int_part.is_empty() {
        return false;
    }
    if int_part.contains('.') {
        let segs: Vec<&str> = int_part.split('.').collect();
        segs.len() >= 2
            && !segs[0].is_empty()
            && segs[0].len() <= 3
            && segs[0].chars().all(|c| c.is_ascii_digit())
            && segs[1..].iter().all(|g| g.len() == 3 && g.chars().all(|c| c.is_ascii_digit()))
    } else {
        int_part.chars().all(|c| c.is_ascii_digit())
    }
}

fn is_standard_decimal(s: &str) -> bool {
    let t = s.strip_prefix('-').or_else(|| s.strip_prefix('+')).unwrap_or(s);
    if t.is_empty() || !t.contains('.') {
        return false;
    }
    let parts: Vec<&str> = t.split('.').collect();
    if parts.len() != 2 || parts[1].is_empty() || !parts[1].chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    let int_part = parts[0];
    if int_part.is_empty() {
        return false;
    }
    if int_part.contains(',') {
        let segs: Vec<&str> = int_part.split(',').collect();
        segs.len() >= 2
            && !segs[0].is_empty()
            && segs[0].len() <= 3
            && segs[0].chars().all(|c| c.is_ascii_digit())
            && segs[1..].iter().all(|g| g.len() == 3 && g.chars().all(|c| c.is_ascii_digit()))
    } else {
        int_part.chars().all(|c| c.is_ascii_digit())
    }
}

fn parse_typed_cell(raw: &str, locale: NumberLocale) -> (Value, Option<String>) {
    if raw.is_empty() || raw == "." || raw == "-" || raw.eq_ignore_ascii_case("null") || raw.eq_ignore_ascii_case("n/a") {
        return (Value::Null, None);
    }
    let (core, marker) = strip_trailing_marker(raw);
    let cleaned = core.trim_end_matches('%').trim();
    if cleaned.eq_ignore_ascii_case("true") {
        return (Value::Bool(true), marker);
    }
    if cleaned.eq_ignore_ascii_case("false") {
        return (Value::Bool(false), marker);
    }

    // Integer check (pure digits, optional sign)
    if let Ok(iv) = cleaned.parse::<i64>() {
        // Keep marker strings like "2026*" as string or integer? Store integer if no marker,
        // or keep string with marker if marker present so "2026*" stays readable while provisional=true.
        if marker.is_some() {
            return (Value::String(raw.to_string()), marker);
        }
        return (json!(iv), None);
    }

    // Decimal check respecting detected column locale
    match locale {
        NumberLocale::European if is_european_decimal(cleaned) => {
            let norm = cleaned.replace('.', "").replace(',', ".");
            if let Ok(fv) = norm.parse::<f64>() {
                return (json!(fv), marker);
            }
        }
        NumberLocale::Standard if is_standard_decimal(cleaned) => {
            let norm = cleaned.replace(',', "");
            if let Ok(fv) = norm.parse::<f64>() {
                return (json!(fv), marker);
            }
        }
        _ => {
            if is_european_decimal(cleaned) {
                let norm = cleaned.replace('.', "").replace(',', ".");
                if let Ok(fv) = norm.parse::<f64>() {
                    return (json!(fv), marker);
                }
            } else if is_standard_decimal(cleaned) {
                let norm = cleaned.replace(',', "");
                if let Ok(fv) = norm.parse::<f64>() {
                    return (json!(fv), marker);
                }
            }
        }
    }

    (Value::String(raw.to_string()), marker)
}

fn value_as_group_label(v: &Value) -> Option<String> {
    match v {
        Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn auto_detect_group_column(columns: &[String], rows: &[Map<String, Value>]) -> Option<String> {
    if rows.len() < 4 || columns.len() < 2 {
        return None;
    }
    for col in columns {
        let mut uniq: HashSet<String> = HashSet::new();
        let mut text_count = 0usize;
        let mut non_null = 0usize;
        for r in rows {
            if let Some(v) = r.get(col) {
                if v.is_null() {
                    continue;
                }
                non_null += 1;
                if let Value::String(s) = v {
                    // Exclude pure year-like dimension values (e.g. "2026*") as primary group when a true entity column exists
                    let core = s.trim().trim_end_matches('*');
                    if core.parse::<i64>().is_err() {
                        text_count += 1;
                    }
                    uniq.insert(s.trim().to_string());
                } else if let Some(lbl) = value_as_group_label(v) {
                    uniq.insert(lbl);
                }
            }
        }
        if non_null == 0 {
            continue;
        }
        let ulen = uniq.len();
        if (2..=50).contains(&ulen) && text_count * 2 >= non_null && rows.len() >= ulen * 2 {
            return Some(col.clone());
        }
    }
    None
}

fn format_compact_row(
    columns: &[String],
    row: &Map<String, Value>,
    omit_col: Option<&str>,
) -> String {
    let parts: Vec<String> = columns
        .iter()
        .filter(|c| omit_col.map(|o| o != c.as_str()).unwrap_or(true))
        .filter_map(|c| {
            let v = row.get(c)?;
            if v.is_null() {
                return None;
            }
            let s = match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            Some(format!("{c}={s}"))
        })
        .collect();
    parts.join(", ")
}
