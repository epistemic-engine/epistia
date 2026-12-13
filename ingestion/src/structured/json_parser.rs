//! Deterministic, 0-LLM JSON structured ingest parser.
//!
//! - Flat arrays of objects (`[{...}, ...]`) reuse the smart tabular/grouping + `AppStore`
//!   overflow logic from `csv_parser::build_tabular_version` (with exact `json_path: "$[i]"`).
//! - Nested JSON documents (`{...}`) build a `structured_document` root + `structured_section`
//!   children with exact `props.json_path`, scalar fields in `node.props`, `contains` edges,
//!   and long prose fields (`>= min_narrative_chars`) placed in `node.body` (`content_class = "narrative"`).

use epistia::{EdgeStatus, SourceVersionInput, VersionedEdgeSpec, VersionedNodeSpec};
use serde_json::{json, Map, Value};

use super::csv_parser::{build_tabular_version, TabularInput};
use super::{
    make_slug, stable_short_hash, ParsedStructuredPayload, StructuredFormat, StructuredIngestOpts,
};

pub(crate) fn parse_json_to_version(
    payload: &str,
    opts: &StructuredIngestOpts,
    effective_at: &str,
) -> Result<ParsedStructuredPayload, String> {
    let root: Value =
        serde_json::from_str(payload.strip_prefix('\u{feff}').unwrap_or(payload))
            .map_err(|e| format!("JSON parse error: {e}"))?;

    // Case 1: top-level array of JSON objects -> smart tabular/grouping pipeline
    if let Value::Array(arr) = &root {
        if !arr.is_empty() && arr.iter().all(Value::is_object) {
            return parse_json_object_array(payload, arr, opts, effective_at);
        }
    }

    // Case 2: nested JSON object (or mixed document)
    let uri = opts.source_uri.trim();
    let uri_hash = stable_short_hash(uri);
    let title = opts
        .title
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| {
            uri.rsplit('/')
                .next()
                .filter(|s| !s.is_empty())
                .unwrap_or("document.json")
                .to_string()
        });

    let root_slug = make_slug(&format!("jdoc-{uri_hash}"));
    let mut nodes: Vec<VersionedNodeSpec> = Vec::new();
    let mut edges: Vec<VersionedEdgeSpec> = Vec::new();
    let max_nodes = opts.max_graph_records.max(1);
    let min_narr = opts.min_narrative_chars;

    let mut narrative_count = 0usize;
    let mut tabular_count = 0usize;

    // Collect root scalar props & prose
    let (root_scalars, root_prose) = extract_scalars_and_prose(&root, min_narr);
    let root_body = if !root_prose.is_empty() {
        narrative_count += 1;
        format!("{title}\n\n{}", root_prose.join("\n\n"))
    } else {
        tabular_count += 1;
        format!("{title} (JSON structured document)")
    };

    let mut root_props = root_scalars;
    root_props.insert("format".into(), json!("json"));
    root_props.insert("json_path".into(), json!("$"));
    root_props.insert(
        "content_class".into(),
        json!(if root_prose.is_empty() { "tabular" } else { "narrative" }),
    );
    nodes.push(VersionedNodeSpec {
        slug: root_slug.clone(),
        kind: "structured_document".into(),
        label: title.clone(),
        body: root_body,
        props: Some(Value::Object(root_props)),
        char_start: Some(0),
        char_end: Some(payload.len().min(600) as i64),
    });

    walk_json_children(
        &root,
        "$",
        &root_slug,
        &title,
        &uri_hash,
        min_narr,
        max_nodes,
        &mut nodes,
        &mut edges,
        &mut narrative_count,
        &mut tabular_count,
    );

    let overall_class = match (narrative_count > 0, tabular_count > 0) {
        (true, false) => "narrative",
        (false, _) => "tabular",
        (true, true) => "mixed",
    };
    let sec_count = nodes.len().saturating_sub(1);
    if let Some(root_node) = nodes.first_mut() {
        if let Some(Value::Object(ref mut m)) = root_node.props {
            m.insert("content_class".into(), json!(overall_class));
            m.insert("section_count".into(), json!(sec_count));
        }
    }

    let row_count = sec_count;
    Ok(ParsedStructuredPayload {
        version_input: SourceVersionInput {
            source_uri: uri.to_string(),
            mime: Some(StructuredFormat::Json.mime().to_string()),
            payload: payload.to_string(),
            effective_at: effective_at.to_string(),
            layer: opts.layer.clone(),
            nodes,
            edges,
        },
        root_slug,
        row_count,
        grouped_by: None,
        stored_in_app_table: false,
        app_table_payload: None,
        content_class: overall_class.to_string(),
        footnotes: Vec::new(),
        preamble: Vec::new(),
    })
}

fn parse_json_object_array(
    payload: &str,
    arr: &[Value],
    opts: &StructuredIngestOpts,
    effective_at: &str,
) -> Result<ParsedStructuredPayload, String> {
    let mut columns: Vec<String> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut rows: Vec<Map<String, Value>> = Vec::with_capacity(arr.len());

    for item in arr {
        if let Value::Object(obj) = item {
            for k in obj.keys() {
                if seen.insert(k.clone()) {
                    columns.push(k.clone());
                }
            }
            rows.push(obj.clone());
        }
    }

    build_tabular_version(
        payload,
        TabularInput {
            format: StructuredFormat::Json,
            delimiter: None,
            columns,
            rows,
            preamble: Vec::new(),
            footnotes: Vec::new(),
            json_paths: true,
        },
        opts,
        effective_at,
    )
}

#[allow(clippy::too_many_arguments)]
fn walk_json_children(
    val: &Value,
    parent_path: &str,
    parent_slug: &str,
    root_title: &str,
    uri_hash: &str,
    min_narr: usize,
    max_nodes: usize,
    nodes: &mut Vec<VersionedNodeSpec>,
    edges: &mut Vec<VersionedEdgeSpec>,
    narrative_count: &mut usize,
    tabular_count: &mut usize,
) {
    if nodes.len() > max_nodes {
        return;
    }
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                if nodes.len() > max_nodes {
                    break;
                }
                let child_path = format!("{parent_path}.{k}");
                match v {
                    Value::Object(_) => {
                        emit_json_section(
                            k,
                            &child_path,
                            v,
                            parent_slug,
                            root_title,
                            uri_hash,
                            min_narr,
                            max_nodes,
                            nodes,
                            edges,
                            narrative_count,
                            tabular_count,
                        );
                    }
                    Value::Array(arr) => {
                        for (idx, elem) in arr.iter().enumerate() {
                            if nodes.len() > max_nodes {
                                break;
                            }
                            if elem.is_object() {
                                let elem_path = format!("{child_path}[{idx}]");
                                let label_hint = elem
                                    .get("title")
                                    .or_else(|| elem.get("name"))
                                    .or_else(|| elem.get("id"))
                                    .and_then(Value::as_str)
                                    .map(|s| format!("{k}: {s}"))
                                    .unwrap_or_else(|| format!("{k}[{idx}]"));
                                emit_json_section(
                                    &label_hint,
                                    &elem_path,
                                    elem,
                                    parent_slug,
                                    root_title,
                                    uri_hash,
                                    min_narr,
                                    max_nodes,
                                    nodes,
                                    edges,
                                    narrative_count,
                                    tabular_count,
                                );
                            }
                        }
                    }
                    _ => {} // scalars already stored in parent's `node.props`
                }
            }
        }
        Value::Array(arr) => {
            for (idx, elem) in arr.iter().enumerate() {
                if nodes.len() > max_nodes {
                    break;
                }
                if elem.is_object() {
                    let elem_path = format!("{parent_path}[{idx}]");
                    emit_json_section(
                        &format!("item[{idx}]"),
                        &elem_path,
                        elem,
                        parent_slug,
                        root_title,
                        uri_hash,
                        min_narr,
                        max_nodes,
                        nodes,
                        edges,
                        narrative_count,
                        tabular_count,
                    );
                }
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_json_section(
    label_hint: &str,
    json_path: &str,
    val: &Value,
    parent_slug: &str,
    root_title: &str,
    uri_hash: &str,
    min_narr: usize,
    max_nodes: usize,
    nodes: &mut Vec<VersionedNodeSpec>,
    edges: &mut Vec<VersionedEdgeSpec>,
    narrative_count: &mut usize,
    tabular_count: &mut usize,
) {
    let shash = stable_short_hash(&format!("{uri_hash}:{json_path}"));
    let slug = make_slug(&format!("jsec-{uri_hash}-{shash}"));
    let (mut scalars, prose) = extract_scalars_and_prose(val, min_narr);
    let is_narrative = !prose.is_empty();
    if is_narrative {
        *narrative_count += 1;
    } else {
        *tabular_count += 1;
    }
    let body = if is_narrative {
        prose.join("\n\n")
    } else {
        let kvs: Vec<String> = scalars
            .iter()
            .take(12)
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        format!("{label_hint} ({json_path}): {}", kvs.join(", "))
    };
    scalars.insert("format".into(), json!("json"));
    scalars.insert("json_path".into(), json!(json_path));
    scalars.insert(
        "content_class".into(),
        json!(if is_narrative { "narrative" } else { "tabular" }),
    );
    nodes.push(VersionedNodeSpec {
        slug: slug.clone(),
        kind: "structured_section".into(),
        label: format!("{root_title} — {label_hint}"),
        body,
        props: Some(Value::Object(scalars)),
        char_start: None,
        char_end: None,
    });
    edges.push(VersionedEdgeSpec {
        src_slug: parent_slug.to_string(),
        rel_label: "contains".into(),
        rel_body: Some("Parent structured node contains child section.".into()),
        dst_slug: slug.clone(),
        status: EdgeStatus::Confirmed,
        section: Some(json_path.to_string()),
        quote: None,
        note: None,
        props: None,
    });

    walk_json_children(
        val,
        json_path,
        &slug,
        root_title,
        uri_hash,
        min_narr,
        max_nodes,
        nodes,
        edges,
        narrative_count,
        tabular_count,
    );
}

fn extract_scalars_and_prose(val: &Value, min_narr: usize) -> (Map<String, Value>, Vec<String>) {
    let mut scalars = Map::new();
    let mut prose = Vec::new();
    if let Value::Object(map) = val {
        for (k, v) in map {
            match v {
                Value::String(s) => {
                    let trimmed = s.trim();
                    if trimmed.len() >= min_narr && trimmed.contains(' ') {
                        prose.push(format!("{k}: {trimmed}"));
                    }
                    scalars.insert(k.clone(), Value::String(trimmed.to_string()));
                }
                Value::Number(_) | Value::Bool(_) | Value::Null => {
                    scalars.insert(k.clone(), v.clone());
                }
                Value::Array(arr) if arr.iter().all(|x| !x.is_object() && !x.is_array()) => {
                    scalars.insert(k.clone(), Value::Array(arr.clone()));
                }
                _ => {}
            }
        }
    }
    (scalars, prose)
}
