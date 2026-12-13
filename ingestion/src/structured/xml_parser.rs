//! Deterministic, 0-LLM XML structured ingest parser (pure Rust via `roxmltree`).
//!
//! Preserves exact document hierarchy, namespaces, attributes, positional XPaths
//! (`/regulation/chapter[2]/article[4]`), exact byte-offset mentions, automatic
//! `references` edges for `id`/`idref`/`ref` cross-links, and deterministic
//! `content_class` (`"narrative"` vs `"tabular"`) classification.

use std::collections::HashMap;

use epistia::{EdgeStatus, SourceVersionInput, VersionedEdgeSpec, VersionedNodeSpec};
use serde_json::{json, Map, Value};

use super::{
    make_slug, stable_short_hash, ParsedStructuredPayload, StructuredFormat, StructuredIngestOpts,
};

pub(crate) fn parse_xml_to_version(
    payload: &str,
    opts: &StructuredIngestOpts,
    effective_at: &str,
) -> Result<ParsedStructuredPayload, String> {
    let cleaned = payload.strip_prefix('\u{feff}').unwrap_or(payload);
    let doc = roxmltree::Document::parse(cleaned).map_err(|e| format!("XML parse error: {e}"))?;
    let root_elem = doc.root_element();

    let uri = opts.source_uri.trim();
    let uri_hash = stable_short_hash(uri);
    let root_tag = root_elem.tag_name().name().to_string();
    let title = opts
        .title
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            root_elem
                .attribute("title")
                .or_else(|| root_elem.attribute("name"))
                .map(String::from)
        })
        .unwrap_or_else(|| {
            uri.rsplit('/')
                .next()
                .filter(|s| !s.is_empty())
                .unwrap_or(&root_tag)
                .to_string()
        });

    let root_slug = make_slug(&format!("xdoc-{uri_hash}"));
    let mut nodes: Vec<VersionedNodeSpec> = Vec::new();
    let mut edges: Vec<VersionedEdgeSpec> = Vec::new();
    let mut id_to_slug: HashMap<String, String> = HashMap::new();
    let mut pending_refs: Vec<(String, String, String)> = Vec::new();

    let max_nodes = opts.max_graph_records.max(1);
    let min_narr = opts.min_narrative_chars;
    let mut narrative_count = 0usize;
    let mut tabular_count = 0usize;

    let root_xpath = format!("/{root_tag}");
    let root_attrs = xml_attrs_json(root_elem);
    let root_ns: Vec<Value> = root_elem
        .namespaces()
        .map(|ns| {
            json!({
                "prefix": ns.name(),
                "uri": ns.uri(),
            })
        })
        .collect();
    if let Some(xml_id) = extract_xml_id(root_elem) {
        id_to_slug.insert(xml_id, root_slug.clone());
    }

    let root_direct_text = direct_and_inline_text(root_elem);
    let root_body = if root_direct_text.len() >= min_narr {
        narrative_count += 1;
        root_direct_text
    } else {
        format!("{title} (XML <{root_tag}> document)")
    };

    nodes.push(VersionedNodeSpec {
        slug: root_slug.clone(),
        kind: "structured_document".into(),
        label: title.clone(),
        body: root_body,
        props: Some(json!({
            "format": "xml",
            "xml_tag": root_tag,
            "xpath": root_xpath,
            "xml_attrs": root_attrs,
            "xml_namespaces": root_ns,
            "content_class": "tabular",
        })),
        char_start: Some(root_elem.range().start as i64),
        char_end: Some(root_elem.range().end.min(cleaned.len()) as i64),
    });

    walk_xml_children(
        root_elem,
        &root_xpath,
        &root_slug,
        &title,
        &uri_hash,
        min_narr,
        max_nodes,
        &mut nodes,
        &mut edges,
        &mut id_to_slug,
        &mut pending_refs,
        &mut narrative_count,
        &mut tabular_count,
    );

    // Resolve XML id/idref cross-references into deterministic `references` edges
    let mut seen_refs = std::collections::HashSet::new();
    for (src_slug, ref_id, xpath) in pending_refs {
        if let Some(dst_slug) = id_to_slug.get(&ref_id) {
            if src_slug != *dst_slug && seen_refs.insert((src_slug.clone(), dst_slug.clone())) {
                edges.push(VersionedEdgeSpec {
                    src_slug,
                    rel_label: "references".into(),
                    rel_body: Some("XML element cross-references another element by id/idref.".into()),
                    dst_slug: dst_slug.clone(),
                    status: EdgeStatus::Confirmed,
                    section: Some(xpath),
                    quote: None,
                    note: Some(format!("idref={ref_id}")),
                    props: Some(json!({"idref": ref_id})),
                });
            }
        }
    }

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
            mime: Some(StructuredFormat::Xml.mime().to_string()),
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

#[allow(clippy::too_many_arguments)]
fn walk_xml_children(
    parent: roxmltree::Node<'_, '_>,
    parent_xpath: &str,
    parent_slug: &str,
    root_title: &str,
    uri_hash: &str,
    min_narr: usize,
    max_nodes: usize,
    nodes: &mut Vec<VersionedNodeSpec>,
    edges: &mut Vec<VersionedEdgeSpec>,
    id_to_slug: &mut HashMap<String, String>,
    pending_refs: &mut Vec<(String, String, String)>,
    narrative_count: &mut usize,
    tabular_count: &mut usize,
) {
    let child_elems: Vec<roxmltree::Node<'_, '_>> =
        parent.children().filter(|c| c.is_element()).collect();
    if child_elems.is_empty() {
        return;
    }

    // Count sibling occurrences per tag so positional XPath `[n]` is emitted accurately
    let mut tag_totals: HashMap<&str, usize> = HashMap::new();
    for ch in &child_elems {
        *tag_totals.entry(ch.tag_name().name()).or_insert(0) += 1;
    }
    let mut tag_seen: HashMap<&str, usize> = HashMap::new();

    for ch in child_elems {
        if nodes.len() > max_nodes {
            break;
        }
        let tag = ch.tag_name().name();
        let idx = {
            let e = tag_seen.entry(tag).or_insert(0);
            *e += 1;
            *e
        };
        let xpath = if tag_totals.get(tag).copied().unwrap_or(0) > 1 {
            format!("{parent_xpath}/{tag}[{idx}]")
        } else {
            format!("{parent_xpath}/{tag}")
        };

        let child_sub_elems: Vec<roxmltree::Node<'_, '_>> =
            ch.children().filter(|c| c.is_element()).collect();
        let all_sub_are_short_leaves = !child_sub_elems.is_empty()
            && child_sub_elems.iter().all(|sc| {
                sc.children().all(|gc| !gc.is_element())
                    && collect_all_text(*sc).len() < min_narr
            });

        let attrs = xml_attrs_json(ch);
        let full_text = collect_all_text(ch);
        let is_leaf_or_narrative_block = child_sub_elems.is_empty()
            || is_narrative_container_tag(tag)
            || all_sub_are_short_leaves;

        // Skip trivial scalar leaf wrappers that only hold a tiny label when already absorbed
        // into parent scalar fields — otherwise create a first-class `structured_section`.
        let is_narrative =
            full_text.len() >= min_narr && full_text.contains(' ') && is_leaf_or_narrative_block;

        let shash = stable_short_hash(&format!("{uri_hash}:{xpath}"));
        let slug = make_slug(&format!("xsec-{uri_hash}-{shash}"));
        if let Some(xml_id) = extract_xml_id(ch) {
            id_to_slug.insert(xml_id, slug.clone());
        }
        for ref_id in extract_xml_refs(ch) {
            pending_refs.push((slug.clone(), ref_id, xpath.clone()));
        }

        let label_hint = element_human_label(ch, tag, idx);
        let mut props_map = Map::new();
        props_map.insert("format".into(), json!("xml"));
        props_map.insert("xml_tag".into(), json!(tag));
        props_map.insert("xpath".into(), json!(xpath));
        props_map.insert("xml_attrs".into(), Value::Object(attrs));
        props_map.insert(
            "content_class".into(),
            json!(if is_narrative { "narrative" } else { "tabular" }),
        );

        let body = if all_sub_are_short_leaves && !is_narrative {
            // Absorb short child leaf elements directly as typed scalar fields on this record node!
            let mut kvs = Vec::new();
            for sc in &child_sub_elems {
                let k = sc.tag_name().name().to_string();
                let v = collect_all_text(*sc);
                if !v.is_empty() {
                    kvs.push(format!("{k}={v}"));
                    props_map.insert(k, Value::String(v));
                }
                for ref_id in extract_xml_refs(*sc) {
                    pending_refs.push((slug.clone(), ref_id, format!("{xpath}/{}", sc.tag_name().name())));
                }
            }
            *tabular_count += 1;
            format!("{label_hint} ({xpath}): {}", kvs.join(", "))
        } else if is_narrative {
            *narrative_count += 1;
            full_text
        } else {
            *tabular_count += 1;
            let direct = direct_and_inline_text(ch);
            if !direct.is_empty() {
                direct
            } else {
                format!("{label_hint} ({xpath})")
            }
        };

        nodes.push(VersionedNodeSpec {
            slug: slug.clone(),
            kind: "structured_section".into(),
            label: format!("{root_title} — {label_hint}"),
            body,
            props: Some(Value::Object(props_map)),
            char_start: Some(ch.range().start as i64),
            char_end: Some(ch.range().end as i64),
        });
        edges.push(VersionedEdgeSpec {
            src_slug: parent_slug.to_string(),
            rel_label: "contains".into(),
            rel_body: Some("Parent XML element contains child element.".into()),
            dst_slug: slug.clone(),
            status: EdgeStatus::Confirmed,
            section: Some(xpath.clone()),
            quote: None,
            note: None,
            props: None,
        });

        // Recurse unless this node absorbed its short leaf fields or is a narrative article leaf
        if !all_sub_are_short_leaves && !(is_narrative && is_narrative_container_tag(tag)) {
            walk_xml_children(
                ch,
                &xpath,
                &slug,
                root_title,
                uri_hash,
                min_narr,
                max_nodes,
                nodes,
                edges,
                id_to_slug,
                pending_refs,
                narrative_count,
                tabular_count,
            );
        } else {
            // Still collect nested id/idref attributes inside absorbed narrative blocks
            collect_descendant_ids_and_refs(ch, &slug, &xpath, id_to_slug, pending_refs);
        }
    }
}

fn collect_descendant_ids_and_refs(
    node: roxmltree::Node<'_, '_>,
    owner_slug: &str,
    xpath: &str,
    id_to_slug: &mut HashMap<String, String>,
    pending_refs: &mut Vec<(String, String, String)>,
) {
    for desc in node.descendants().filter(|d| d.is_element() && *d != node) {
        if let Some(id) = extract_xml_id(desc) {
            id_to_slug.entry(id).or_insert_with(|| owner_slug.to_string());
        }
        for r in extract_xml_refs(desc) {
            pending_refs.push((owner_slug.to_string(), r, xpath.to_string()));
        }
    }
}

fn xml_attrs_json(node: roxmltree::Node<'_, '_>) -> Map<String, Value> {
    let mut m = Map::new();
    for a in node.attributes() {
        m.insert(a.name().to_string(), Value::String(a.value().to_string()));
    }
    m
}

fn extract_xml_id(node: roxmltree::Node<'_, '_>) -> Option<String> {
    for a in node.attributes() {
        if a.name().eq_ignore_ascii_case("id") || a.name().eq_ignore_ascii_case("eId") {
            let v = a.value().trim();
            if !v.is_empty() {
                return Some(v.to_string());
            }
        }
    }
    None
}

fn extract_xml_refs(node: roxmltree::Node<'_, '_>) -> Vec<String> {
    let mut out = Vec::new();
    for a in node.attributes() {
        let name = a.name().to_ascii_lowercase();
        if name == "idref" || name == "ref" || name == "refers_to" || name == "refersto" || name == "href" {
            let raw = a.value().trim().trim_start_matches('#');
            if !raw.is_empty() && !raw.contains("://") {
                out.push(raw.to_string());
            }
        }
    }
    out
}

fn element_human_label(node: roxmltree::Node<'_, '_>, tag: &str, idx: usize) -> String {
    for attr in ["title", "name", "nr", "num", "number", "id", "code"] {
        if let Some(v) = node.attribute(attr) {
            let vt = v.trim();
            if !vt.is_empty() {
                return format!("{tag} {vt}");
            }
        }
    }
    format!("{tag}[{idx}]")
}

fn is_narrative_container_tag(tag: &str) -> bool {
    matches!(
        tag.to_ascii_lowercase().as_str(),
        "article" | "artikel" | "paragraph" | "p" | "clause" | "recital" | "section" | "lid" | "note" | "abstract"
    )
}

fn direct_and_inline_text(node: roxmltree::Node<'_, '_>) -> String {
    let mut parts = Vec::new();
    for ch in node.children() {
        if ch.is_text() {
            if let Some(t) = ch.text() {
                let tr = t.trim();
                if !tr.is_empty() {
                    parts.push(tr.to_string());
                }
            }
        }
    }
    parts.join(" ")
}

fn collect_all_text(node: roxmltree::Node<'_, '_>) -> String {
    let mut parts = Vec::new();
    for desc in node.descendants() {
        if desc.is_text() {
            if let Some(t) = desc.text() {
                let tr = t.trim();
                if !tr.is_empty() {
                    parts.push(tr.to_string());
                }
            }
        }
    }
    parts.join(" ")
}
