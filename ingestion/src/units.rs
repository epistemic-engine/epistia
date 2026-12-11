//! Hybrid Structure + Semantic Reading-Unit Splitter (Knowledge-Graph-First).
//!
//! - Short Markdown documents that fit within `max_unit_chars` (default 4,500 chars)
//!   are read in **one single pass** so cross-section relations stay intact.
//! - Longer documents (papers, books, PDFs, web pages) are split first on logical
//!   Markdown heading boundaries (`#` / `##` / `###`), ignoring headings inside
//!   fenced code blocks (` ``` ` / `~~~`) and preserving exact UTF-8 byte spans.
//! - When an embedder is available (`split_reading_units_semantic`), oversized
//!   sections and heading-less documents are split at **semantic topic-shift valleys**
//!   (lowest cosine similarity between adjacent paragraphs within 40%–100% of
//!   `max_unit_chars`), using a single batched embedding call.
//! - Every unit after the first carries a compact read-only `prev_context` bridge
//!   (for resolving pronouns/anaphora without RAG overlap duplication) plus a
//!   compact `doc_outline` (TOC) while keeping `char_start..char_end` strictly
//!   non-overlapping and exact.

use epistia::Embedder;
use serde::{Deserialize, Serialize};

pub const DEFAULT_MAX_UNIT_CHARS: usize = 4_500;
const PREV_CONTEXT_MAX_CHARS: usize = 600;
const DOC_OUTLINE_MAX_CHARS: usize = 700;
const SEMANTIC_EMBED_CLIP_CHARS: usize = 1_200;
const SEMANTIC_MERGE_MIN_COSINE: f32 = 0.45;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadingUnit {
    /// Document title + logical section path (e.g. `"Book > Chapter 2 > Architecture"`).
    pub heading: String,
    pub text: String,
    /// Exact UTF-8 byte range inside the original Markdown document.
    pub char_start: usize,
    pub char_end: usize,
    /// Optional read-only trailing context from the previous unit for pronoun/reference resolution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prev_context: Option<String>,
    /// Optional compact document outline (section headings) so deep units keep document-wide context.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc_outline: Option<String>,
    /// Deterministic detected language of the source document (e.g. `"English"`, `"Dutch"`),
    /// injected explicitly into the extraction prompt so multilingual LLMs never drift languages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_language: Option<String>,
}

#[derive(Debug, Clone)]
struct Section {
    heading: String,
    start: usize,
    end: usize,
}

#[derive(Debug, Clone, Copy)]
struct ParaSpan {
    /// Byte offset relative to the section start.
    start: usize,
    end: usize,
}

/// Pure structural split (no embedder): Markdown headings + paragraph fallback,
/// enriched with read-only `prev_context` bridges and `doc_outline`.
pub fn split_reading_units(title: &str, markdown: &str, max_unit_chars: usize) -> Vec<ReadingUnit> {
    if markdown.trim().is_empty() {
        return Vec::new();
    }
    let limit = max_unit_chars.max(256);
    if markdown.len() <= limit {
        return vec![ReadingUnit {
            heading: title.to_string(),
            text: markdown.to_string(),
            char_start: 0,
            char_end: markdown.len(),
            prev_context: None,
            doc_outline: None,
            source_language: detect_document_language(markdown).map(String::from),
        }];
    }

    let sections = parse_sections(title, markdown);
    let outline = build_doc_outline(title, &sections);
    let lang = detect_document_language(markdown).map(String::from);
    let mut units: Vec<ReadingUnit> = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut cur_end: usize = 0;
    let mut cur_headings: Vec<String> = Vec::new();

    for sec in sections {
        let sec_len = sec.end.saturating_sub(sec.start);
        if sec_len == 0 || markdown[sec.start..sec.end].trim().is_empty() {
            continue;
        }
        if sec_len > limit {
            flush_merged(title, markdown, &mut units, &mut cur_start, cur_end, &mut cur_headings);
            split_oversized_section(&sec, markdown, limit, &mut units);
            continue;
        }
        if let Some(s) = cur_start {
            if sec.end - s <= limit {
                cur_end = sec.end;
                if cur_headings.last() != Some(&sec.heading) {
                    cur_headings.push(sec.heading);
                }
                continue;
            }
            flush_merged(title, markdown, &mut units, &mut cur_start, cur_end, &mut cur_headings);
        }
        cur_start = Some(sec.start);
        cur_end = sec.end;
        cur_headings.push(sec.heading);
    }
    flush_merged(title, markdown, &mut units, &mut cur_start, cur_end, &mut cur_headings);
    attach_context_and_outline(&mut units, outline, lang);
    units
}

/// Hybrid structural + embedding-guided semantic splitter.
///
/// Uses the configured `embedder` in a single batch call per oversized section (or
/// heading-less document) to cut at the strongest semantic topic shift (lowest cosine
/// similarity between adjacent paragraphs within 40%–100% of `max_unit_chars`), and
/// avoids gluing semantically unrelated sibling sections together. Falls back
/// transparently to [`split_reading_units`] when `embedder` is `None` or fails.
pub async fn split_reading_units_semantic(
    title: &str,
    markdown: &str,
    max_unit_chars: usize,
    embedder: Option<&dyn Embedder>,
) -> Vec<ReadingUnit> {
    let Some(embedder) = embedder else {
        return split_reading_units(title, markdown, max_unit_chars);
    };
    if markdown.trim().is_empty() {
        return Vec::new();
    }
    let limit = max_unit_chars.max(256);
    if markdown.len() <= limit {
        return vec![ReadingUnit {
            heading: title.to_string(),
            text: markdown.to_string(),
            char_start: 0,
            char_end: markdown.len(),
            prev_context: None,
            doc_outline: None,
            source_language: detect_document_language(markdown).map(String::from),
        }];
    }

    let sections: Vec<Section> = parse_sections(title, markdown)
        .into_iter()
        .filter(|sec| {
            sec.end > sec.start && !markdown[sec.start..sec.end].trim().is_empty()
        })
        .collect();
    if sections.is_empty() {
        return Vec::new();
    }
    let outline = build_doc_outline(title, &sections);
    let lang = detect_document_language(markdown).map(String::from);

    // Optional lightweight section-level embeddings to avoid mashing unrelated
    // consecutive sections together when packing small sections up to `limit`.
    let small_indices: Vec<usize> = sections
        .iter()
        .enumerate()
        .filter(|(_, s)| s.end - s.start <= limit)
        .map(|(i, _)| i)
        .collect();
    let mut section_vecs: Vec<Option<Vec<f32>>> = vec![None; sections.len()];
    if small_indices.len() >= 2 {
        let texts: Vec<String> = small_indices
            .iter()
            .map(|&i| clip_for_embed(&markdown[sections[i].start..sections[i].end]))
            .collect();
        if let Ok(vecs) = embedder.embed(&texts).await {
            if vecs.len() == small_indices.len() {
                for (idx, v) in small_indices.into_iter().zip(vecs) {
                    section_vecs[idx] = Some(v);
                }
            }
        }
    }

    let mut units: Vec<ReadingUnit> = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut cur_end: usize = 0;
    let mut cur_headings: Vec<String> = Vec::new();
    let mut cur_last_sec_idx: Option<usize> = None;
    let min_keep_bytes = (limit as f32 * 0.35) as usize;

    for (sec_idx, sec) in sections.iter().enumerate() {
        let sec_len = sec.end.saturating_sub(sec.start);
        if sec_len > limit {
            flush_merged(title, markdown, &mut units, &mut cur_start, cur_end, &mut cur_headings);
            cur_last_sec_idx = None;
            split_oversized_section_semantic(sec, markdown, limit, embedder, &mut units).await;
            continue;
        }

        if let Some(s) = cur_start {
            let fits = sec.end - s <= limit;
            let cur_substantial = cur_end.saturating_sub(s) >= min_keep_bytes;
            let semantically_unrelated = if cur_substantial {
                match (cur_last_sec_idx.and_then(|pi| section_vecs[pi].as_deref()), section_vecs[sec_idx].as_deref()) {
                    (Some(a), Some(b)) => cosine_sim(a, b) < SEMANTIC_MERGE_MIN_COSINE,
                    _ => false,
                }
            } else {
                false
            };

            if fits && !semantically_unrelated {
                cur_end = sec.end;
                if cur_headings.last() != Some(&sec.heading) {
                    cur_headings.push(sec.heading.clone());
                }
                cur_last_sec_idx = Some(sec_idx);
                continue;
            }
            flush_merged(title, markdown, &mut units, &mut cur_start, cur_end, &mut cur_headings);
        }

        cur_start = Some(sec.start);
        cur_end = sec.end;
        cur_headings.push(sec.heading.clone());
        cur_last_sec_idx = Some(sec_idx);
    }

    flush_merged(title, markdown, &mut units, &mut cur_start, cur_end, &mut cur_headings);
    attach_context_and_outline(&mut units, outline, lang);
    units
}

fn flush_merged(
    title: &str,
    markdown: &str,
    units: &mut Vec<ReadingUnit>,
    cur_start: &mut Option<usize>,
    cur_end: usize,
    cur_headings: &mut Vec<String>,
) {
    if let Some(s) = cur_start.take() {
        let slice = &markdown[s..cur_end];
        if !slice.trim().is_empty() {
            let heading = if cur_headings.len() <= 1 {
                cur_headings.first().cloned().unwrap_or_else(|| title.to_string())
            } else {
                format!("{} .. {}", cur_headings[0], cur_headings[cur_headings.len() - 1])
            };
            units.push(ReadingUnit {
                heading,
                text: slice.to_string(),
                char_start: s,
                char_end: cur_end,
                prev_context: None,
                doc_outline: None,
                source_language: None,
            });
        }
        cur_headings.clear();
    }
}

fn build_doc_outline(title: &str, sections: &[Section]) -> Option<String> {
    let mut seen: Vec<String> = Vec::new();
    for s in sections {
        let h = s.heading.trim();
        if !h.is_empty() && h != title && !seen.iter().any(|x| x == h) {
            seen.push(h.to_string());
        }
    }
    if seen.len() < 2 {
        return None;
    }
    let mut out = format!("Document: {title}\nSections:\n");
    for h in seen.iter().take(24) {
        let short = h.strip_prefix(&format!("{title} > ")).unwrap_or(h);
        let line = format!("- {short}\n");
        if out.len() + line.len() > DOC_OUTLINE_MAX_CHARS {
            out.push_str("- …\n");
            break;
        }
        out.push_str(&line);
    }
    Some(out.trim_end().to_string())
}

/// Normalize a user-supplied language flag or name (`"en"`, `"nl"`, `"Dutch"`, `"auto"`, etc.)
/// into a canonical prompt language label. Returns `None` for empty strings or `"auto"`.
pub fn normalize_language_label(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return None;
    }
    let mapped = match trimmed.to_ascii_lowercase().as_str() {
        "en" | "eng" | "english" => "English",
        "nl" | "nld" | "dut" | "dutch" | "nederlands" => "Dutch",
        "de" | "deu" | "ger" | "german" | "deutsch" => "German",
        "fr" | "fra" | "fre" | "french" | "français" | "francais" => "French",
        "es" | "spa" | "spanish" | "español" | "espanol" => "Spanish",
        "it" | "ita" | "italian" | "italiano" => "Italian",
        "pt" | "por" | "portuguese" | "português" | "portugues" => "Portuguese",
        "pl" | "pol" | "polish" | "polski" => "Polish",
        "sv" | "swe" | "swedish" | "svenska" => "Swedish",
        "ja" | "jpn" | "japanese" => "Japanese",
        "zh" | "zho" | "chi" | "chinese" => "Chinese",
        "ko" | "kor" | "korean" => "Korean",
        "ru" | "rus" | "russian" => "Russian",
        "uk" | "ukr" | "ukrainian" => "Ukrainian",
        "ar" | "ara" | "arabic" => "Arabic",
        _ => return Some(trimmed.to_string()),
    };
    Some(mapped.to_string())
}

/// Fast, deterministic, zero-dependency language detector over the document's prose.
///
/// Recognizes non-Latin scripts via Unicode ranges (Japanese, Korean, Chinese,
/// Russian/Ukrainian Cyrillic, Arabic) and 9 Latin-script languages via high-frequency
/// function words (English, Dutch, German, French, Spanish, Italian, Portuguese,
/// Polish, Swedish).
pub fn detect_document_language(text: &str) -> Option<&'static str> {
    let sample: String = text.chars().take(12_000).collect();

    // 1. Non-Latin script detection (Unicode ranges, zero dependencies)
    let mut kana = 0usize;
    let mut hangul = 0usize;
    let mut cjk = 0usize;
    let mut cyrillic = 0usize;
    let mut uk_markers = 0usize;
    let mut arabic = 0usize;
    let mut latin = 0usize;

    for ch in sample.chars() {
        match ch {
            '\u{3040}'..='\u{30FF}' => kana += 1,
            '\u{AC00}'..='\u{D7AF}' | '\u{1100}'..='\u{11FF}' => hangul += 1,
            '\u{4E00}'..='\u{9FFF}' => cjk += 1,
            '\u{0400}'..='\u{04FF}' => {
                cyrillic += 1;
                if matches!(ch, 'ї' | 'Ї' | 'є' | 'Є' | 'ґ' | 'Ґ' | 'і' | 'І') {
                    uk_markers += 1;
                }
            }
            '\u{0600}'..='\u{06FF}' => arabic += 1,
            c if c.is_ascii_alphabetic() => latin += 1,
            _ => {}
        }
    }

    if kana >= 6 && (kana + cjk) * 2 >= latin {
        return Some("Japanese");
    }
    if hangul >= 6 && hangul * 2 >= latin {
        return Some("Korean");
    }
    if cjk >= 8 && cjk * 2 >= latin {
        return Some("Chinese");
    }
    if cyrillic >= 12 && cyrillic > latin {
        return Some(if uk_markers >= 2 { "Ukrainian" } else { "Russian" });
    }
    if arabic >= 12 && arabic > latin {
        return Some("Arabic");
    }

    // 2. Latin-script function-word scoring (9 European languages)
    const EN: &[&str] = &[
        "the", "and", "of", "to", "that", "for", "with", "this", "from", "are", "which",
        "their", "have", "been", "these", "also", "between", "using", "into", "such",
        "however", "where", "when", "while", "our", "we",
    ];
    const NL: &[&str] = &[
        "de", "het", "een", "van", "en", "voor", "met", "dat", "niet", "zijn", "wordt",
        "worden", "ook", "maar", "door", "deze", "naar", "bij", "uit", "kan", "omdat",
        "waarbij", "tussen", "zoals", "binnen", "heeft", "kunnen",
    ];
    const DE: &[&str] = &[
        "der", "das", "und", "ist", "nicht", "mit", "für", "auf", "von", "ein", "eine",
        "werden", "wird", "durch", "auch", "oder", "sind", "nach", "über", "zwischen",
    ];
    const FR: &[&str] = &[
        "le", "la", "les", "des", "une", "dans", "pour", "avec", "que", "qui", "est",
        "sont", "par", "sur", "plus", "comme", "mais", "cette", "entre", "nous",
    ];
    const ES: &[&str] = &[
        "el", "los", "las", "del", "una", "para", "con", "que", "por", "como", "pero",
        "esta", "entre", "sobre", "desde", "también", "puede", "son",
    ];
    const IT: &[&str] = &[
        "il", "gli", "della", "delle", "degli", "nella", "nelle", "che", "non", "per",
        "con", "sono", "come", "anche", "questo", "questa", "tra", "dalla", "essere",
    ];
    const PT: &[&str] = &[
        "os", "as", "dos", "das", "uma", "para", "com", "que", "por", "como", "não",
        "são", "pelo", "pela", "mais", "também", "entre", "sobre", "esta", "este",
    ];
    const PL: &[&str] = &[
        "jest", "nie", "oraz", "przez", "jako", "które", "który", "która", "można",
        "dla", "się", "tego", "tym", "aby", "ponieważ", "między", "również", "tylko",
    ];
    const SV: &[&str] = &[
        "och", "att", "det", "som", "för", "med", "inte", "till", "från", "eller",
        "denna", "detta", "genom", "mellan", "även", "samt", "vara", "kan",
    ];

    let mut scores = [
        ("English", 0usize),
        ("Dutch", 0usize),
        ("German", 0usize),
        ("French", 0usize),
        ("Spanish", 0usize),
        ("Italian", 0usize),
        ("Portuguese", 0usize),
        ("Polish", 0usize),
        ("Swedish", 0usize),
    ];

    for raw in sample.split(|c: char| !c.is_alphabetic()) {
        if raw.len() < 2 || raw.len() > 16 {
            continue;
        }
        let w = raw.to_lowercase();
        let ws = w.as_str();
        if EN.contains(&ws) { scores[0].1 += 1; }
        if NL.contains(&ws) { scores[1].1 += 1; }
        if DE.contains(&ws) { scores[2].1 += 1; }
        if FR.contains(&ws) { scores[3].1 += 1; }
        if ES.contains(&ws) { scores[4].1 += 1; }
        if IT.contains(&ws) { scores[5].1 += 1; }
        if PT.contains(&ws) { scores[6].1 += 1; }
        if PL.contains(&ws) { scores[7].1 += 1; }
        if SV.contains(&ws) { scores[8].1 += 1; }
    }

    scores.sort_by_key(|a| std::cmp::Reverse(a.1));
    if scores[0].1 >= 4 && scores[0].1 > scores[1].1 {
        Some(scores[0].0)
    } else {
        None
    }
}

fn attach_context_and_outline(
    units: &mut [ReadingUnit],
    outline: Option<String>,
    source_language: Option<String>,
) {
    for u in units.iter_mut() {
        u.source_language = source_language.clone();
    }
    if units.len() <= 1 {
        return;
    }
    for u in units.iter_mut() {
        u.doc_outline = outline.clone();
    }
    for i in 1..units.len() {
        let trailing = extract_trailing_context(&units[i - 1].text, PREV_CONTEXT_MAX_CHARS);
        units[i].prev_context = match (units[i].prev_context.take(), trailing) {
            (Some(existing), Some(tr)) => Some(format!("{existing}\n{tr}")),
            (Some(existing), None) => Some(existing),
            (None, Some(tr)) => Some(tr),
            (None, None) => None,
        };
    }
}

/// Extract the trailing 1–2 paragraphs (capped to `max_chars` at a clean sentence
/// or paragraph boundary) for read-only pronoun/reference resolution.
fn extract_trailing_context(prev_text: &str, max_chars: usize) -> Option<String> {
    let trimmed = prev_text.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Split on blank lines, ignore bare heading paragraphs, pick the last prose paragraph(s) up to max_chars.
    let paras: Vec<&str> = trimmed
        .split("\n\n")
        .map(str::trim)
        .filter(|p| !p.is_empty() && !p.lines().all(|l| l.trim_start().starts_with('#')))
        .collect();
    if paras.is_empty() {
        return None;
    }
    let mut chosen: Vec<&str> = Vec::new();
    let mut total = 0usize;
    for &p in paras.iter().rev() {
        if chosen.is_empty() {
            if p.chars().count() <= max_chars {
                chosen.push(p);
                total = p.chars().count();
            } else {
                // Single long trailing paragraph: take its trailing `max_chars` starting at a sentence/word boundary.
                let tail = take_trailing_chars(p, max_chars);
                return if tail.is_empty() { None } else { Some(tail) };
            }
        } else if total + p.chars().count() + 2 <= max_chars && chosen.len() < 2 {
            chosen.push(p);
            total += p.chars().count() + 2;
        } else {
            break;
        }
    }
    chosen.reverse();
    Some(chosen.join("\n\n"))
}

fn take_trailing_chars(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        return s.to_string();
    }
    let start = chars.len() - max_chars;
    let slice: String = chars[start..].iter().collect();
    // Prefer starting cleanly after a sentence end (". ", "? ", "! ") or whitespace.
    for pat in [". ", "? ", "! "] {
        if let Some(idx) = slice.find(pat) {
            let after = slice[idx + pat.len()..].trim();
            if after.chars().count() >= 80 {
                return after.to_string();
            }
        }
    }
    if let Some(ws) = slice.find(char::is_whitespace) {
        return slice[ws..].trim().to_string();
    }
    slice.trim().to_string()
}

fn clip_for_embed(s: &str) -> String {
    let t = s.trim();
    if t.chars().count() <= SEMANTIC_EMBED_CLIP_CHARS {
        t.to_string()
    } else {
        t.chars().take(SEMANTIC_EMBED_CLIP_CHARS).collect()
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom > 1e-12 { dot / denom } else { 0.0 }
}

fn parse_paragraphs(slice: &str) -> Vec<ParaSpan> {
    let mut paras: Vec<ParaSpan> = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut cur_end: usize = 0;
    let mut in_fence: Option<char> = None;
    let mut pos = 0usize;

    for raw_line in slice.split_inclusive('\n') {
        let line_start = pos;
        pos += raw_line.len();
        let trimmed = raw_line.trim();

        if let Some(fc) = in_fence {
            if cur_start.is_none() {
                cur_start = Some(line_start);
            }
            cur_end = pos;
            if trimmed.starts_with(&fc.to_string().repeat(3)) {
                in_fence = None;
            }
            continue;
        }

        if trimmed.starts_with("```") {
            in_fence = Some('`');
            if cur_start.is_none() {
                cur_start = Some(line_start);
            }
            cur_end = pos;
            continue;
        }
        if trimmed.starts_with("~~~") {
            in_fence = Some('~');
            if cur_start.is_none() {
                cur_start = Some(line_start);
            }
            cur_end = pos;
            continue;
        }

        if trimmed.is_empty() {
            if let Some(s) = cur_start.take() {
                // Include the separating blank line in the span end so consecutive
                // units reconstruct contiguous byte offsets without gaps.
                paras.push(ParaSpan { start: s, end: pos });
            }
        } else {
            if cur_start.is_none() {
                cur_start = Some(line_start);
            }
            cur_end = pos;
        }
    }

    if let Some(s) = cur_start {
        paras.push(ParaSpan {
            start: s,
            end: cur_end.max(slice.len()),
        });
    }
    paras
}

async fn split_oversized_section_semantic(
    sec: &Section,
    markdown: &str,
    limit: usize,
    embedder: &dyn Embedder,
    out: &mut Vec<ReadingUnit>,
) {
    let slice = &markdown[sec.start..sec.end];
    // Markdown tables must never be split via prose paragraph embeddings — route directly
    // to table-safe line/group splitting so every chunk retains the table header.
    if section_contains_markdown_table(slice) {
        split_oversized_section(sec, markdown, limit, out);
        return;
    }
    let paras = parse_paragraphs(slice);
    if paras.len() < 3 {
        split_oversized_section(sec, markdown, limit, out);
        return;
    }

    let texts: Vec<String> = paras
        .iter()
        .map(|p| clip_for_embed(&slice[p.start..p.end]))
        .collect();
    let vecs = match embedder.embed(&texts).await {
        Ok(v) if v.len() == paras.len() => v,
        _ => {
            split_oversized_section(sec, markdown, limit, out);
            return;
        }
    };

    // Adjacent cosine similarities: `sims[k]` measures cohesion across boundary between `k` and `k+1`.
    let sims: Vec<f32> = (0..vecs.len() - 1)
        .map(|i| cosine_sim(&vecs[i], &vecs[i + 1]))
        .collect();

    let min_window = (limit as f32 * 0.40) as usize;
    let mut cur = 0usize;
    let mut part_idx = 0usize;

    while cur < paras.len() {
        let start_byte = paras[cur].start;
        // If a single paragraph alone exceeds `limit`, fall back to line splitting for just that paragraph.
        if paras[cur].end - start_byte > limit {
            let sub_sec = Section {
                heading: sec.heading.clone(),
                start: sec.start + start_byte,
                end: sec.start + paras[cur].end,
            };
            let before = out.len();
            split_oversized_section(&sub_sec, markdown, limit, out);
            for u in &mut out[before..] {
                part_idx += 1;
                u.heading = format!("{} (part {})", sec.heading, part_idx);
            }
            cur += 1;
            continue;
        }

        // Find farthest paragraph `max_end` that still fits within `limit`.
        let mut max_end = cur;
        while max_end + 1 < paras.len() && paras[max_end + 1].end - start_byte <= limit {
            max_end += 1;
        }

        // If the entire remainder of the section fits, emit it cleanly without cutting.
        let cut_end = if max_end == paras.len() - 1 {
            max_end
        } else {
            // Choose the strongest semantic valley (lowest cosine sim[k]) among
            // candidate boundaries where the resulting unit is at least 40% of `limit`.
            let mut best_k = max_end;
            let mut best_sim = sims[max_end];
            for k in cur..max_end {
                let bytes_len = paras[k].end - start_byte;
                if bytes_len >= min_window && sims[k] < best_sim {
                    best_sim = sims[k];
                    best_k = k;
                }
            }
            best_k
        };

        let abs_s = sec.start + start_byte;
        let abs_e = sec.start + paras[cut_end].end;
        let txt = &markdown[abs_s..abs_e];
        if !txt.trim().is_empty() {
            part_idx += 1;
            out.push(ReadingUnit {
                heading: format!("{} (part {})", sec.heading, part_idx),
                text: txt.to_string(),
                char_start: abs_s,
                char_end: abs_e,
                prev_context: None,
                doc_outline: None,
                source_language: None,
            });
        }
        cur = cut_end + 1;
    }
}

fn parse_sections(title: &str, markdown: &str) -> Vec<Section> {
    let mut sections: Vec<Section> = Vec::new();
    let mut path: Vec<String> = vec![title.to_string()];
    let mut sec_start = 0usize;
    let mut sec_heading = title.to_string();
    let mut in_fence: Option<char> = None;

    // Iterate over exact line byte slices preserving LF and CRLF offsets.
    let mut pos = 0usize;
    for raw_line in markdown.split_inclusive('\n') {
        let line_start = pos;
        pos += raw_line.len();
        let line = raw_line.trim_end_matches(&['\r', '\n'][..]);
        let trimmed = line.trim_start();

        // Track fenced code blocks (` ``` ` or `~~~`) so `# comments` inside code
        // are NEVER misparsed as Markdown headings.
        if let Some(fence_ch) = in_fence {
            if trimmed.starts_with(&fence_ch.to_string().repeat(3)) {
                in_fence = None;
            }
            continue;
        } else if trimmed.starts_with("```") {
            in_fence = Some('`');
            continue;
        } else if trimmed.starts_with("~~~") {
            in_fence = Some('~');
            continue;
        }

        if let Some((level, heading_text)) = parse_atx_heading(trimmed) {
            if line_start > sec_start {
                sections.push(Section {
                    heading: sec_heading.clone(),
                    start: sec_start,
                    end: line_start,
                });
            }
            path.truncate(level);
            while path.len() < level {
                path.push(String::new());
            }
            path.push(heading_text.to_string());
            let clean_path: Vec<&str> = path.iter().map(String::as_str).filter(|s| !s.is_empty()).collect();
            sec_heading = clean_path.join(" > ");
            sec_start = line_start;
        }
    }

    if sec_start < markdown.len() {
        sections.push(Section {
            heading: sec_heading,
            start: sec_start,
            end: markdown.len(),
        });
    }
    sections
}

fn parse_atx_heading(trimmed: &str) -> Option<(usize, &str)> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = &trimmed[hashes..];
    if !rest.is_empty() && !rest.starts_with(' ') && !rest.starts_with('\t') {
        return None;
    }
    let text = rest.trim().trim_end_matches('#').trim();
    if text.is_empty() {
        return None;
    }
    Some((hashes, text))
}

fn is_md_table_row(line: &str) -> bool {
    let t = line.trim();
    t.starts_with('|') && t.len() >= 3 && t.matches('|').count() >= 2
}

fn is_md_table_separator(line: &str) -> bool {
    let t = line.trim();
    if !t.starts_with('|') || !t.contains('-') {
        return false;
    }
    t.chars()
        .all(|c| c == '|' || c == '-' || c == ':' || c.is_whitespace())
}

fn section_contains_markdown_table(slice: &str) -> bool {
    let mut prev_is_row = false;
    for line in slice.lines() {
        if prev_is_row && is_md_table_separator(line) {
            return true;
        }
        prev_is_row = is_md_table_row(line);
    }
    false
}

/// Extract the first non-empty group cell (column 0, falling back to column 1) of a Markdown row.
fn md_table_row_group_key(line: &str) -> Option<String> {
    let t = line.trim().trim_start_matches('|').trim_end_matches('|');
    let mut cols = t.split('|').map(|c| c.trim());
    let c0 = cols.next().unwrap_or("");
    if !c0.is_empty() {
        return Some(c0.to_string());
    }
    let c1 = cols.next().unwrap_or("");
    if !c1.is_empty() {
        Some(c1.to_string())
    } else {
        None
    }
}

/// Detect whether `slice` contains a Markdown table and split it cleanly on line/group
/// boundaries while repeating the exact header + separator line on every continuation part
/// and carrying trailing footnote/source lines in `prev_context`.
fn try_split_markdown_table_section(
    sec: &Section,
    markdown: &str,
    limit: usize,
    out: &mut Vec<ReadingUnit>,
) -> bool {
    let slice = &markdown[sec.start..sec.end];
    let lines: Vec<(usize, &str)> = {
        let mut v = Vec::new();
        let mut off = 0usize;
        for l in slice.split_inclusive('\n') {
            v.push((off, l));
            off += l.len();
        }
        v
    };

    let mut header_idx: Option<usize> = None;
    for i in 0..lines.len().saturating_sub(1) {
        if is_md_table_row(lines[i].1) && is_md_table_separator(lines[i + 1].1) {
            header_idx = Some(i);
            break;
        }
    }
    let Some(hdr_i) = header_idx else {
        return false;
    };

    let sep_i = hdr_i + 1;
    let mut body_end = sep_i + 1;
    while body_end < lines.len() && is_md_table_row(lines[body_end].1) {
        body_end += 1;
    }
    if body_end <= sep_i + 1 {
        return false;
    }

    let preamble_end_byte = lines[hdr_i].0;
    let preamble = &slice[..preamble_end_byte];
    let header_block = format!("{}{}", lines[hdr_i].1, lines[sep_i].1);
    let trailing_start_byte = if body_end < lines.len() {
        lines[body_end].0
    } else {
        slice.len()
    };
    let trailing = &slice[trailing_start_byte..];
    let trailing_note = trailing
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" | ");

    let row_keys: Vec<Option<String>> = (sep_i + 1..body_end)
        .map(|idx| md_table_row_group_key(lines[idx].1))
        .collect();
    let has_repeating_groups = row_keys
        .windows(2)
        .any(|w| w[0].is_some() && w[0] == w[1]);

    let short_preamble_ctx = {
        let trimmed = preamble.trim();
        if !trimmed.is_empty() && trimmed.len() <= 200 {
            Some(trimmed.to_string())
        } else {
            None
        }
    };

    let data_start = sep_i + 1;
    let mut cur = data_start;
    let mut part_idx = 0usize;
    let min_group_window = (limit as f32 * 0.60) as usize;

    while cur < body_end {
        part_idx += 1;
        let is_first = part_idx == 1;
        let prefix = if is_first {
            format!("{preamble}{header_block}")
        } else {
            header_block.clone()
        };
        let avail = limit.saturating_sub(prefix.len()).max(256);

        let mut max_end = cur;
        let mut acc_bytes = 0usize;
        while max_end < body_end {
            let rlen = lines[max_end].1.len();
            if max_end > cur && acc_bytes + rlen > avail {
                break;
            }
            acc_bytes += rlen;
            max_end += 1;
        }

        let mut cut = max_end;
        if max_end < body_end && has_repeating_groups && max_end > cur + 1 {
            let mut running = prefix.len();
            let mut best_group_cut: Option<usize> = None;
            for r in cur..max_end {
                running += lines[r].1.len();
                let next_r = r + 1;
                if next_r < body_end && running >= min_group_window {
                    let k_cur = &row_keys[r - data_start];
                    let k_nxt = &row_keys[next_r - data_start];
                    if k_cur != k_nxt {
                        best_group_cut = Some(next_r);
                    }
                }
            }
            if let Some(gc) = best_group_cut {
                cut = gc;
            }
        }

        let is_last = cut >= body_end;
        let mut chunk_text = String::with_capacity(limit + 64);
        chunk_text.push_str(&prefix);
        for (_, line) in &lines[cur..cut] {
            chunk_text.push_str(line);
        }
        if is_last && !trailing.trim().is_empty() {
            chunk_text.push_str(trailing);
        }

        let abs_s = if is_first {
            sec.start
        } else {
            sec.start + lines[cur].0
        };
        let abs_e = if is_last {
            sec.end
        } else {
            sec.start + lines[cut].0
        };

        let mut ctx_parts: Vec<String> = Vec::new();
        if !is_first {
            if let Some(p) = &short_preamble_ctx {
                ctx_parts.push(format!("Table context: {p}"));
            }
        }
        if !is_last && !trailing_note.is_empty() {
            ctx_parts.push(format!("Table footnotes: {trailing_note}"));
        }
        let prev_context = if ctx_parts.is_empty() {
            None
        } else {
            Some(ctx_parts.join("\n"))
        };

        out.push(ReadingUnit {
            heading: format!("{} (part {})", sec.heading, part_idx),
            text: chunk_text,
            char_start: abs_s,
            char_end: abs_e,
            prev_context,
            doc_outline: None,
            source_language: None,
        });
        cur = cut;
    }

    true
}

fn split_oversized_section(sec: &Section, markdown: &str, limit: usize, out: &mut Vec<ReadingUnit>) {
    if try_split_markdown_table_section(sec, markdown, limit, out) {
        return;
    }
    let slice = &markdown[sec.start..sec.end];
    let mut part_start = 0usize;
    let mut last_safe_break = 0usize;
    let mut in_fence: Option<char> = None;
    let mut pos = 0usize;
    let mut part_idx = 0usize;

    let emit = |start: usize, end: usize, idx: &mut usize, out: &mut Vec<ReadingUnit>| {
        let abs_s = sec.start + start;
        let abs_e = sec.start + end;
        let txt = &markdown[abs_s..abs_e];
        if !txt.trim().is_empty() {
            *idx += 1;
            out.push(ReadingUnit {
                heading: format!("{} (part {})", sec.heading, *idx),
                text: txt.to_string(),
                char_start: abs_s,
                char_end: abs_e,
                prev_context: None,
                doc_outline: None,
                source_language: None,
            });
        }
    };

    for raw_line in slice.split_inclusive('\n') {
        let line_start = pos;
        pos += raw_line.len();
        let trimmed = raw_line.trim();

        if let Some(fc) = in_fence {
            if trimmed.starts_with(&fc.to_string().repeat(3)) {
                in_fence = None;
                last_safe_break = pos;
            }
        } else if trimmed.starts_with("```") {
            in_fence = Some('`');
        } else if trimmed.starts_with("~~~") {
            in_fence = Some('~');
        } else if trimmed.is_empty() {
            // Blank line outside a code block = clean paragraph break.
            last_safe_break = pos;
        }

        if pos - part_start > limit {
            let cut = if last_safe_break > part_start {
                last_safe_break
            } else if line_start > part_start {
                line_start
            } else {
                pos
            };
            emit(part_start, cut, &mut part_idx, out);
            part_start = cut;
            last_safe_break = cut;
        }
    }

    if part_start < slice.len() {
        emit(part_start, slice.len(), &mut part_idx, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;

    struct TopicMockEmbedder;

    #[async_trait]
    impl Embedder for TopicMockEmbedder {
        fn model(&self) -> &str {
            "mock-topic"
        }
        fn dim(&self) -> usize {
            2
        }
        async fn embed(&self, texts: &[String]) -> epistia::Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .map(|t| {
                    if t.to_lowercase().contains("beveiliging") || t.to_lowercase().contains("security") {
                        vec![0.0, 1.0]
                    } else {
                        vec![1.0, 0.0]
                    }
                })
                .collect())
        }
    }

    #[tokio::test]
    async fn semantic_splitter_cuts_at_topic_valley_and_populates_context_bridge() {
        let p1 = "Architectuur overzicht: Epistia gebruikt een SQLite kennisgraaf met deterministische traversals en herleidbare beslissingen voor betrouwbare opslag.";
        let p2 = "Architectuur detail: De core gebruikt hybride zoekopdrachten met FTS5 en vector embeddings om relevante knopen snel terug te vinden in de graaf.";
        let p3 = "Beveiliging en toegang: Alle externe verbindingen vereisen een Bearer token zodat remote API endpoints nooit onbeschermd openstaan op het netwerk.";
        let p4 = "Beveiliging audit: Schrijfacties zoals review en ingestie staan standaard uit tenzij expliciet geactiveerd via de debug-vlag tijdens het starten.";
        let doc = format!("{p1}\n\n{p2}\n\n{p3}\n\n{p4}");

        // Limit fits 3 paragraphs (p1+p2+p3) mechanically, so mechanical split would mash p3 into Unit 1.
        // Semantic valley between p2 (architectuur, [1,0]) and p3 (beveiliging, [0,1]) sits at ~50% of limit -> cuts cleanly between p2 and p3!
        let limit = p1.len() + p2.len() + p3.len() + 20;
        let units = split_reading_units_semantic("Ontwerp", &doc, limit, Some(&TopicMockEmbedder)).await;

        assert_eq!(units.len(), 2, "expected clean 2-unit split at semantic valley");
        assert!(units[0].text.contains("Architectuur overzicht") && units[0].text.contains("Architectuur detail"));
        assert!(!units[0].text.contains("Beveiliging"));
        assert!(units[1].text.contains("Beveiliging en toegang") && units[1].text.contains("Beveiliging audit"));

        // Exact non-overlapping byte spans
        assert_eq!(&doc[units[0].char_start..units[0].char_end], units[0].text);
        assert_eq!(&doc[units[1].char_start..units[1].char_end], units[1].text);
        assert!(units[0].char_end <= units[1].char_start);

        // Read-only context bridge carries trailing paragraph from unit 0 into unit 1
        assert!(units[0].prev_context.is_none());
        let bridge = units[1].prev_context.as_deref().expect("prev_context populated");
        assert!(bridge.contains("Architectuur detail"));
    }

    #[tokio::test]
    async fn semantic_splitter_populates_doc_outline_and_keeps_unrelated_sections_apart() {
        let s1 = "# Architectuur\nEpistia bouwt een duurzame kennisgraaf met SQLite en herleidbare bronvermeldingen voor elk feit en elke relatie in de database.\n\n";
        let s2 = "# Beveiliging\nElke externe verbinding vereist authenticatie en schrijfacties zijn standaard geblokkeerd totdat de beheerder ze aanzet.\n";
        let doc = format!("{s1}{s2}");

        // Limit is slightly larger than s1+s2? Wait: make doc > limit with 3 sections so it doesn't single-pass!
        let s3 = "\n# Prestaties\nDe zoekengine combineert BM25 en vectoren met sub-milliseconde latentie op lokale opslag.\n";
        let full = format!("{doc}{s3}");
        let limit = s1.len() + s2.len() + 20;
        let units = split_reading_units_semantic("Handboek", &full, limit, Some(&TopicMockEmbedder)).await;

        assert!(units.len() >= 2);
        // Unit 0 should NOT glue unrelated `# Beveiliging` onto `# Architectuur`
        assert!(units[0].text.contains("Architectuur"));
        assert!(!units[0].text.contains("Beveiliging"));
        let outline = units[0].doc_outline.as_deref().expect("doc_outline populated");
        assert!(outline.contains("Architectuur") && outline.contains("Beveiliging") && outline.contains("Prestaties"));
        assert_eq!(units[0].source_language.as_deref(), Some("Dutch"));
    }

    #[test]
    fn language_detector_distinguishes_english_dutch_german_and_french() {
        assert_eq!(
            detect_document_language("This paper introduces GraphRAG and evaluates it across multiple benchmarks with strong results from our experiments."),
            Some("English")
        );
        assert_eq!(
            detect_document_language("Dit document beschrijft de architectuur van het systeem en hoe de gegevens door een grafendatabase worden verwerkt."),
            Some("Dutch")
        );
        assert_eq!(
            detect_document_language("Dieses Dokument beschreibt die Architektur des Systems und wie die Daten durch eine Datenbank verarbeitet werden."),
            Some("German")
        );
        assert_eq!(
            detect_document_language("Ce document présente les principes de la plateforme et comment les données sont traitées par le système."),
            Some("French")
        );
        assert_eq!(
            detect_document_language("Questo documento descrive la struttura della piattaforma e come gli utenti possono accedere alle informazioni con sicurezza."),
            Some("Italian")
        );
        assert_eq!(
            detect_document_language("Este documento descreve os princípios da plataforma e como as informações dos usuários são processadas pelo sistema."),
            Some("Portuguese")
        );
        assert_eq!(
            detect_document_language("Ten dokument opisuje architekturę systemu oraz sposób, w jaki dane są przetwarzane przez bazę grafową, ponieważ jest to kluczowe."),
            Some("Polish")
        );
        assert_eq!(
            detect_document_language("Detta dokument beskriver hur systemet fungerar och att användare kan söka mellan olika källor utan problem."),
            Some("Swedish")
        );
        assert_eq!(
            detect_document_language("このドキュメントは知識グラフとハイブリッド検索のアーキテクチャを説明します。"),
            Some("Japanese")
        );
        assert_eq!(
            detect_document_language("本文档介绍了单文件知识图谱数据库与混合检索的架构设计与实现细节。"),
            Some("Chinese")
        );
        assert_eq!(
            detect_document_language("이 문서는 단일 파일 지식 그래프와 하이브리드 검색 엔진의 아키텍처를 설명합니다."),
            Some("Korean")
        );
        assert_eq!(
            detect_document_language("Этот документ описывает архитектуру графовой базы данных и гибридного поиска."),
            Some("Russian")
        );
        assert_eq!(
            detect_document_language("Цей документ описує архітектуру графової бази даних та гібридного пошуку і перевірки фактів."),
            Some("Ukrainian")
        );
        assert_eq!(
            detect_document_language("يصف هذا المستند بنية قاعدة بيانات الرسم البياني المعرفي والبحث الهجين."),
            Some("Arabic")
        );

        assert_eq!(normalize_language_label("auto"), None);
        assert_eq!(normalize_language_label("nl"), Some("Dutch".into()));
        assert_eq!(normalize_language_label("ja"), Some("Japanese".into()));
        assert_eq!(normalize_language_label("Finnish"), Some("Finnish".into()));
    }

    #[test]
    fn markdown_table_splitter_repeats_headers_and_preserves_group_boundaries() {
        let mut md = String::from("# Provincial Rates\nAnnual provincial surcharge percentages.\n\n| Regio | Jaar | Tarief |\n| --- | --- | ---: |\n");
        let provinces = [
            "Groningen (PV)", "Friesland (PV)", "Drenthe (PV)", "Overijssel (PV)",
            "Flevoland (PV)", "Gelderland (PV)", "Utrecht (PV)", "Noord-Holland (PV)",
            "Zuid-Holland (PV)", "Zeeland (PV)", "Noord-Brabant (PV)", "Limburg (PV)",
        ];
        for (p_idx, prov) in provinces.iter().enumerate() {
            for yr in 2018..=2026 {
                let marker = if yr == 2026 { "*" } else { "" };
                md.push_str(&format!(
                    "| {prov} | {yr}{marker} | {:.1} (provincial surcharge table entry number {p_idx}-{yr}) |\n",
                    70.0 + p_idx as f64 + (yr - 2018) as f64 * 0.5
                ));
            }
        }
        md.push_str("\nBron: Statistics Office\n* Voorlopige cijfers\n");
        assert!(md.len() > 8000, "expected >8KB table, got {} bytes", md.len());

        let units = split_reading_units("Rates", &md, 4500);
        assert!(units.len() >= 2, "expected table to split into >=2 units, got {}", units.len());

        for (i, u) in units.iter().enumerate() {
            assert!(
                u.text.contains("| Regio | Jaar | Tarief |\n| --- | --- | ---: |\n"),
                "unit {i} must repeat the exact Markdown table header + separator:\n{}",
                &u.text[..u.text.len().min(300)]
            );
        }
        assert!(
            units[0]
                .prev_context
                .as_deref()
                .is_some_and(|c| c.contains("Bron: Statistics Office")),
            "part 1 should carry table footnotes in prev_context: {:?}",
            units[0].prev_context
        );
        assert!(units.last().unwrap().text.contains("Bron: Statistics Office"));

        // Verify no province group was split mid-group across consecutive units!
        for pair in units.windows(2) {
            let last_prov_a = pair[0]
                .text
                .lines()
                .rev()
                .find(|l| is_md_table_row(l) && !is_md_table_separator(l) && !l.contains("| Regio |"))
                .and_then(md_table_row_group_key);
            let first_prov_b = pair[1]
                .text
                .lines()
                .find(|l| is_md_table_row(l) && !is_md_table_separator(l) && !l.contains("| Regio |"))
                .and_then(md_table_row_group_key);
            assert_ne!(
                last_prov_a, first_prov_b,
                "entity group {:?} should not be split across units!",
                last_prov_a
            );
        }
    }
}
