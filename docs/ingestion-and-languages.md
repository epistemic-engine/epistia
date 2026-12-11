# Ingestion, Incremental Updates & Supported Languages

`epistia-ingest` turns Markdown documents (or converted PDFs, DOCX, and web pages) into a verified, bi-temporal knowledge graph — preserving each document's original language and skipping unchanged sections on updates.

---

## 1. How Document Ingestion Works

1. **Smart chunking with context bridges:** Short documents (`≤ 4,500` chars) are read in a single pass. Longer documents are split along Markdown headings and semantic boundaries while carrying a read-only document outline and preceding context bridge across chunks.
2. **Graph-aware extraction:** Before extracting each section, Epistia pulls relevant existing entities and 1-hop relationships from your graph so new sections reuse established labels and link across documents rather than creating duplicates.
3. **Verbatim provenance & semantic deduplication:** Extracted entities are anchored to exact character offsets in the source text and deduplicated against existing nodes (protecting version numbers, acronyms, and distinct variants from false merges).
4. **Verification & conflict detection (`--entail --check-contradictions`):** Newly extracted edges start `proposed` and are verified by the configured Judge against the verbatim source spans, recording any contradictions explicitly.

---

## 2. Incremental `v1 → v2` Document Updates (`--update`)

When a specification, policy, or handbook changes, pass `--update` with the same document URI:

```bash
epistia-ingest knowledge.db ./docs/policy-v2.md \
  --update --reference-date 2026-01-01 --entail --check-contradictions
```

- **Unchanged sections:** Skipped completely (**0 LLM calls**); their source evidence migrates cleanly to the new document version.
- **Modified or removed sections:** Multi-source facts recalculate confidence from remaining sources; facts backed only by the removed text close cleanly with `valid_until = 2026-01-01` (`superseded`) instead of disappearing.
- **New or modified sections:** Extracted with `valid_from = 2026-01-01`, so `as_of` queries cleanly separate v1 from v2.

---

## 3. Supported Natural Languages

Epistia keeps extracted labels, descriptions, notes, and quotes in the **source document's own language** instead of drifting into English.

### Automatic Detection (15 Languages Built In)
Deterministic, zero-dependency detection runs automatically during document ingestion and free-text memory notes:

| Script Family | Automatically Detected Languages |
|---|---|
| **Latin-script (9)** | English (`en`), Dutch (`nl`), German (`de`), French (`fr`), Spanish (`es`), Italian (`it`), Portuguese (`pt`), Polish (`pl`), Swedish (`sv`) |
| **Non-Latin scripts (6)** | Japanese (`ja`), Chinese (`zh`), Korean (`ko`), Russian (`ru`), Ukrainian (`uk`), Arabic (`ar`) |

### Explicit Language Override (`--language`)
For short technical snippets, bilingual texts, or any other language (e.g. Finnish, Turkish, Greek), specify the language explicitly:

```bash
epistia-ingest ./knowledge.db ./spec.md --language nl
epistia-ingest ./knowledge.db ./notes.md --language Finnish
```

### Multilingual Search
- **Full-text search:** SQLite FTS5 (`porter unicode61` with non-destructive stopword filtering across EN, NL, DE, FR, ES, IT, PT) and PostgreSQL `'simple'` `tsvector` (language-neutral so non-English terms are never mangled by English stemming).
- **Semantic search:** Pair with a multilingual embedding model (such as `qwen3-embedding:4b`, `bge-m3`, or `text-embedding-3-small`) for CJK and cross-lingual recall.

---

## 4. Supported Document Formats

| Format | How to Ingest | External Requirement |
|---|---|---|
| **CSV, TSV, JSON, XML** | Directly via `epistia-ingest` (`ingest_structured`) or Epistia Studio **Ingest → Upload** — bypasses Docling, preserves exact structure/types/footnotes/XPaths in `layer = "base"` + `node.props` (0 LLM calls; optional `--evaluate dataset\|auto` for Layer-2) | None |
| **Markdown (`.md`, `.txt`)** | Directly via `epistia-ingest` (with table-safe Markdown splitting that repeats table headers across parts) or Epistia Studio **Ingest** tab | None |
| **HTML & Web URLs** | Epistia Studio **Ingest → URL** (uses Docling Serve if available, otherwise pure-Rust HTML-to-Markdown fallback) | None for fallback |
| **PDF, DOCX, PPTX, XLSX, AsciiDoc** | `epistia-convert` or Epistia Studio **Ingest → Upload** | Docling Serve (`EPISTIA_DOCLING_URL`, default `http://127.0.0.1:5001`) |
