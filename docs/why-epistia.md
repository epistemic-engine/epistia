# Why **Epistia**?

**Epistia** (`/ɛˈpɪs.ti.ə/`, *eh-PIS-tee-uh*) is a calibrated neuro-symbolic knowledge graph and application-state engine built in Rust.

---

## 1. Etymology: *Epistēmē* vs. *Doxa*

In classical Greek philosophy, **epistēmē** (*ἐπιστήμη*) means **justified, grounded knowledge** — beliefs backed by traceable evidence, reasoning, and verification. It stands in deliberate contrast to **doxa** (*δόξα*): mere opinion, ungrounded assumption, or plausible-sounding guesswork.

Modern AI retrieval and memory systems overwhelmingly produce *doxa*:
- Vector similarity retrieves top-k chunks regardless of whether any chunk actually answers the question.
- Generative LLMs narrate fluent, high-confidence prose even when evidence is missing, weak, outdated, or mutually contradictory.
- Absence of evidence in a database is silently collapsed into a confident *"no"* (Closed-World Assumption).

**Epistia** is built to move AI memory from *doxa* toward *epistēmē*.

---

## 2. How the Name Maps to the Architecture

Every core design decision in Epistia reflects its name:

| Epistemic Principle | Concrete Mechanism in Epistia |
|---|---|
| **Judgement ≠ Narration** | Calibrated single-forward-pass decision models (System One's Jev, or open-weights local alternatives such as Kev on Ollama) emit explicit probabilities, margins, and replayable decision logs (`decision` table) with zero generated tokens. Generative LLMs only extract, route, or narrate — never act as the source of epistemic truth. |
| **Honest Uncertainty** | When evidence is weak, split, or missing, Epistia refuses to fabricate certainty and returns explicit verdicts: `uncertain`, `conflicting`, `no_evidence`, `none_relevant`, `open_world_unproven`, or `supported_within_known_graph`. |
| **Multi-Source Corroboration** | Independent sources attaching to the same relation combine via damped log-odds (`edge_evidence`), strengthening corroborated facts while never inflating negative scores. |
| **Bi-Temporal Provenance** | Facts carry both system time (`created_at`) and real-world validity intervals (`[valid_from, valid_until)`), anchored to verbatim character-offset `mention` spans. Superseded knowledge stays auditable at any point in time (`as_of`). |
| **Layered & Pure Knowledge** | Domain enrichments and verified community summaries live in toggleable overlay layers without mutating `base`; application documents, chat threads, and Undo/Redo audit logs live in isolated `app_*` tables (`AppStore`) so operational UI state never pollutes graph recall. |

---

## 3. Naming & Ecosystem Conventions

- **Project name:** **Epistia** (capitalized in prose; lowercase `epistia` in code, URLs, and package identifiers)
- **Visual inspector:** **Epistia Studio**
- **Repository:** `https://github.com/epistemic-engine/epistia`
- **Workspace crates & binaries:**
  - `epistia` — Core graph & application-state library (`SqliteStore` + optional `PostgresStore`)
  - `epistia-ingest` — Incremental multilingual document ingestion & operational memory
  - `epistia-ask` — Neuro-symbolic query router & deterministic executor (8 `QueryPlan`s)
  - `epistia-mcp` — Model Context Protocol (MCP) stdio server
  - `epistia-view` — Epistia Studio HTTP API & embedded web UI
  - `epistia-manage` — Graph diagnostics, coverage & calibration tooling
  - `epistia-convert` — Document-to-Markdown converter (Docling + HTML fallback)
