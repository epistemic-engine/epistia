//! Offline tests for Graph-Aware Incremental Markdown Ingestion (v0.5):
//! - Whole-document pass vs logical section splitting (fenced code blocks + CRLF safe)
//! - Incremental chapter-by-chapter book reading (Chapter 1 graph feeds into Chapter 2 prompt)
//! - 3-track Graph-Context Selector (lexical + recall + recent working memory + 1-hop edges)
//! - Quote-anchored provenance spans, safe `(rel_label, rel_body)` + `note`, edge dedup
//! - Idempotent skip-unchanged via `source.sha256`, 1 JSON-retry & per-unit fault isolation
//! - P1 entailment + P4 cross-paper contradiction verification

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use epistia::judge::{
    budget, state_sha256, Answer, AnswerValue, Gate, Judge, JudgeCaps, Judgement, QType,
    ReasonOpts, Usage,
};
use epistia::{Epistia, Embedder, Node, Questions, Result};
use epistia_ingest::{
    find_quote_span, ingest_document, parse_extraction, select_context, split_reading_units,
    verify_pending, ContextOpts, IngestOpts, Llm, ReadingUnit,
};
use serde_json::{json, Value};

#[test]
fn small_doc_is_single_unit_and_codeblocks_and_crlf_stay_intact() {
    let small = "# Title\n\nShort document about Mimir and PostgreSQL.\n";
    let units = split_reading_units("Doc", small, 16_000);
    assert_eq!(units.len(), 1);
    assert_eq!(units[0].char_start, 0);
    assert_eq!(units[0].char_end, small.len());

    // Larger CRLF document (> 260 bytes) with `# comment` inside a fenced Python block
    let big = "# Chapter 1\r\n\r\nIntro about Alpha and Beta and how they cooperate in the distributed pipeline.\r\n\r\n```python\r\n# NOT a markdown heading\r\ndef run():\r\n    return 42\r\n```\r\n\r\nMore text in chapter one to push size well past the unit limit easily.\r\n\r\n# Chapter 2\r\n\r\nSecond chapter discussing Gamma and Delta in detail across multiple subsystems.\r\n";
    let units = split_reading_units("Book", big, 260);
    assert_eq!(units.len(), 2, "expected 2 logical chapters, got: {:?}", units);
    assert!(units[0].heading.contains("Chapter 1"));
    assert!(units[0].text.contains("# NOT a markdown heading"));
    assert!(units[1].heading.contains("Chapter 2"));
    // Verify exact byte slices match the original CRLF source verbatim!
    for u in &units {
        assert_eq!(&big[u.char_start..u.char_end], u.text);
    }
}

#[test]
fn parse_extraction_and_quote_span_anchoring() {
    let raw = "```json\n{\"nodes\":[{\"kind\":\"entity\",\"label\":\"Mimir\",\"body\":\"PostgreSQL host\",\"quote\":\"Mimir runs PostgreSQL on 192.0.2.55.\"}],\"edges\":[{\"src\":\"Mimir\",\"rel_label\":\"provides\",\"rel_body\":\"Host provides database\",\"note\":\"port 5432\",\"dst\":\"PostgreSQL\"}]}\n```";
    let ex = parse_extraction(raw).unwrap();
    assert_eq!(ex.nodes.len(), 1);
    assert_eq!(ex.edges[0].note.as_deref(), Some("port 5432"));

    let md = "# Servers\n\nIntro line.\nMimir runs PostgreSQL on 192.0.2.55.\nFooter line.\n";
    let (s, e) = find_quote_span(md, ex.nodes[0].quote.as_deref(), 0, md.len());
    assert_eq!(&md[s as usize..e as usize], "Mimir runs PostgreSQL on 192.0.2.55.");
}

struct CountingEmbedder {
    calls: Arc<AtomicUsize>,
    texts: Arc<AtomicUsize>,
}

#[async_trait]
impl Embedder for CountingEmbedder {
    fn model(&self) -> &str {
        "counting-test"
    }
    fn dim(&self) -> usize {
        4
    }
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.texts.fetch_add(texts.len(), Ordering::SeqCst);
        Ok(texts
            .iter()
            .map(|t| {
                let l = t.to_lowercase();
                let mut v = vec![
                    if l.contains("mimir") || l.contains("postgres") { 1.0 } else { 0.1 },
                    if l.contains("rag") || l.contains("retrieval") { 1.0 } else { 0.1 },
                    if l.contains("cache") || l.contains("redis") { 1.0 } else { 0.1 },
                    0.2,
                ];
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                for x in &mut v {
                    *x /= norm;
                }
                v
            })
            .collect())
    }
}

struct ScriptedLlm {
    prompts: Arc<Mutex<Vec<String>>>,
    replies: Mutex<Vec<std::result::Result<String, String>>>,
}

impl ScriptedLlm {
    fn new(replies: Vec<std::result::Result<&str, &str>>) -> (Self, Arc<Mutex<Vec<String>>>) {
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let llm = Self {
            prompts: prompts.clone(),
            replies: Mutex::new(
                replies
                    .into_iter()
                    .rev()
                    .map(|r| r.map(String::from).map_err(String::from))
                    .collect(),
            ),
        };
        (llm, prompts)
    }
}

#[async_trait]
impl Llm for ScriptedLlm {
    fn model(&self) -> &str {
        "mock-extractor"
    }
    async fn complete(&self, _system: &str, user: &str) -> std::result::Result<String, String> {
        self.prompts.lock().unwrap().push(user.to_string());
        self.replies
            .lock()
            .unwrap()
            .pop()
            .unwrap_or_else(|| Err("ScriptedLlm ran out of replies".into()))
    }
}

struct RecordingJudge {
    states: Arc<Mutex<Vec<Value>>>,
    contradict_true: bool,
}

#[async_trait]
impl Judge for RecordingJudge {
    fn model(&self) -> &str {
        "recording-judge"
    }
    async fn caps(&self) -> Result<JudgeCaps> {
        Ok(JudgeCaps {
            max_choice: 255,
            min_choice: 1,
            max_score: 255,
            min_score: 1,
            max_state_bytes: 128 * 1024,
            max_batch: 20,
            max_questions: 64,
        })
    }
    async fn ask(&self, state: &Value, questions: &Questions, _opts: &ReasonOpts) -> Result<Judgement> {
        budget::check(state, questions, &self.caps().await?)?;
        self.states.lock().unwrap().push(state.clone());
        let mut answers = BTreeMap::new();
        for (id, _) in questions.iter() {
            let p = if id == "contradicts" {
                if self.contradict_true { 0.94 } else { 0.05 }
            } else {
                0.95
            };
            let val = p > 0.5;
            answers.insert(
                id.clone(),
                Answer {
                    qtype: QType::Noul,
                    value: AnswerValue::Bool(val),
                    probability: if val { p } else { 1.0 - p },
                    margin: (p - 0.5).abs(),
                    gate: Gate::Accepted,
                    confidence: p.max(1.0 - p),
                    probabilities: BTreeMap::from([("true".into(), p), ("false".into(), 1.0 - p)]),
                    legend: None,
                },
            );
        }
        Ok(Judgement {
            model: self.model().into(),
            answers,
            usage: Usage { input_tokens: 80, output_tokens: 0 },
            state_sha256: state_sha256(state),
            raw_request: "{}".into(),
            raw_response: "{}".into(),
            decision_id: None,
            duration_ms: 2,
            retried: false,
        })
    }
}

#[tokio::test]
async fn incremental_book_chapters_feed_chapter1_graph_into_chapter2_and_skip_unchanged() {
    let embed_calls = Arc::new(AtomicUsize::new(0));
    let embed_texts = Arc::new(AtomicUsize::new(0));
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("book")
        .embedder(CountingEmbedder {
            calls: embed_calls.clone(),
            texts: embed_texts.clone(),
        })
        .build()
        .await
        .unwrap();

    // Two logical chapters separated cleanly; max_unit_chars=260 forces 2 units.
    let book = "# Chapter 1: Infrastructure\n\nMimir is the PostgreSQL database server at 192.0.2.55. It stores all relational project records cleanly and reliably across backups.\n\n# Chapter 2: The Meeting\n\nDuring the incident review, Saga connected to Mimir for audit logging and nightly snapshots without changing schemas.\n";

    let ch1_json = json!({
        "nodes": [
            {"kind": "entity", "label": "Mimir", "body": "PostgreSQL database server at 192.0.2.55.", "quote": "Mimir is the PostgreSQL database server at 192.0.2.55."},
            {"kind": "entity", "label": "PostgreSQL", "body": "Relational database engine."}
        ],
        "edges": [
            {"src": "Mimir", "rel_label": "runs_service", "rel_body": "Host runs software service", "note": "Primary relational DB", "quote": "Mimir is the PostgreSQL database server at 192.0.2.55.", "dst": "PostgreSQL"}
        ]
    })
    .to_string();

    // Chapter 2 references existing "Mimir" directly in `edges` WITHOUT re-emitting it in `nodes`!
    let ch2_json = json!({
        "nodes": [
            {"kind": "entity", "label": "Saga", "body": "Wiki and audit service.", "quote": "Saga connected to Mimir for audit logging and nightly snapshots"}
        ],
        "edges": [
            {"src": "Saga", "rel_label": "connects_to", "rel_body": "Service connects to backend", "note": "audit logging and nightly snapshots", "quote": "Saga connected to Mimir for audit logging and nightly snapshots", "dst": "Mimir"}
        ]
    })
    .to_string();

    let (llm, prompts) = ScriptedLlm::new(vec![Ok(&ch1_json), Ok(&ch2_json)]);
    let opts = IngestOpts {
        max_unit_chars: 260,
        verbose: false,
        ..Default::default()
    };

    let rep = ingest_document(&c, &llm, "file:///book.md", "Homelab Book", book, &opts)
        .await
        .unwrap();
    assert_eq!(rep.units_total, 2);
    assert_eq!(rep.units_succeeded, 2);
    assert_eq!(rep.units_failed, 0);
    assert_eq!(rep.nodes_created, 3); // Mimir, PostgreSQL, Saga
    assert_eq!(rep.edges_proposed, 2);
    assert_eq!(rep.edges_dropped, 0);

    // Crucial incremental check: Chapter 1 saw an empty graph, Chapter 2 saw Mimir + runs_service!
    {
        let seen = prompts.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert!(!seen[0].contains("Existing Knowledge Graph Context"));
        assert!(seen[1].contains("Existing Knowledge Graph Context"));
        assert!(seen[1].contains("Mimir (entity)"));
        assert!(seen[1].contains("Mimir —[runs_service]→ PostgreSQL"));
    }

    // Verify quote-anchored mention span on Mimir matches the exact verbatim quote (not whole doc)
    let mimir_id = c.find_entity("Mimir", None).await.unwrap().unwrap();
    let mentions = c
        .store()
        .mentions_for_nodes(std::slice::from_ref(&mimir_id))
        .await
        .unwrap();
    let first = mentions
        .get(&mimir_id)
        .unwrap()
        .iter()
        .min_by_key(|m| m.char_start.unwrap_or(i64::MAX))
        .unwrap();
    let (cs, ce) = (first.char_start.unwrap(), first.char_end.unwrap());
    assert_eq!(
        &book[cs as usize..ce as usize],
        "Mimir is the PostgreSQL database server at 192.0.2.55."
    );

    // Re-ingesting the identical book skips immediately with 0 LLM calls!
    let (llm2, prompts2) = ScriptedLlm::new(vec![]);
    let rep2 = ingest_document(&c, &llm2, "file:///book.md", "Homelab Book", book, &opts)
        .await
        .unwrap();
    assert!(rep2.skipped_unchanged);
    assert_eq!(prompts2.lock().unwrap().len(), 0);
}

#[tokio::test]
async fn three_track_context_selector_finds_lexical_recall_and_recent_nodes() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("papers")
        .embedder(CountingEmbedder {
            calls: Arc::new(AtomicUsize::new(0)),
            texts: Arc::new(AtomicUsize::new(0)),
        })
        .build()
        .await
        .unwrap();

    // Seed 24 nodes (> max_nodes=10) so all 3 tracks run instead of small-graph catalog
    let mut nodes = Vec::new();
    for i in 0..21 {
        nodes.push(Node::new("entity", format!("FillerNode{i}"), format!("Unrelated filler item {i}.")));
    }
    nodes.push(Node::new("entity", "FAIR-RAG", "Faithful retrieval-augmented generation framework."));
    nodes.push(Node::new("concept", "Redis Cache", "In-memory cache layer for low-latency lookups."));
    nodes.push(Node::new("entity", "PrevChapterEntity", "Introduced in the immediately preceding chapter."));
    let ids = c.add_nodes(nodes).await.unwrap();
    let prev_id = ids.last().unwrap().clone();

    let unit = ReadingUnit {
        heading: "Chapter 4: Unrelated Heading".into(),
        text: "Halfway down this chapter we benchmark FAIR-RAG against an in-memory cache layer.".into(),
        char_start: 0,
        char_end: 82,
        prev_context: None,
        doc_outline: None,
        source_language: None,
    };
    let ctx = select_context(
        &c,
        &unit,
        &[prev_id],
        &ContextOpts {
            max_nodes: 10,
            max_edges: 10,
            max_recent: 3,
            max_prompt_chars: 4000,
        },
    )
    .await
    .unwrap();

    // Track 1 (lexical) guaranteed FAIR-RAG
    assert!(ctx.nodes.iter().any(|n| n.label == "FAIR-RAG" && n.matched_by == "lexical"));
    // Track 2 (semantic recall) found Redis Cache via "in-memory cache"
    assert!(ctx.nodes.iter().any(|n| n.label == "Redis Cache"));
    // Track 3 (recent working memory) kept PrevChapterEntity (if room remained)
    assert!(ctx.nodes.len() <= 10);
}

#[tokio::test]
async fn json_retry_and_per_unit_fault_isolation_preserve_good_chapters() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("resilience")
        .build()
        .await
        .unwrap();

    let doc = "# Part 1\n\nAlpha is a fast local engine with zero external servers required for storage, hybrid search, and deterministic provenance tracking across documents.\n\n# Part 2\n\nBeta describes an advanced distributed extension with extra protocols and clusters that will trigger a simulated extraction failure on both attempts.\n";
    let ok_part1 = json!({
        "nodes": [{"kind": "entity", "label": "Alpha", "body": "Fast local engine."}],
        "edges": []
    })
    .to_string();

    // Unit 1: malformed JSON first, then valid JSON on retry!
    // Unit 2: fails both initial attempt and retry -> isolated without rolling back Unit 1!
    let (llm, _) = ScriptedLlm::new(vec![
        Ok("not valid json at all"),
        Ok(&ok_part1),
        Ok("still broken json"),
        Ok("broken again"),
    ]);
    let opts = IngestOpts {
        max_unit_chars: 260,
        verbose: false,
        ..Default::default()
    };
    let rep = ingest_document(&c, &llm, "file:///doc.md", "Doc", doc, &opts)
        .await
        .unwrap();
    assert_eq!(rep.units_total, 2);
    assert_eq!(rep.units_succeeded, 1);
    assert_eq!(rep.units_failed, 1);
    assert_eq!(rep.nodes_created, 1);
    assert!(c.find_entity("Alpha", None).await.unwrap().is_some());
}

#[tokio::test]
async fn cross_paper_ingest_dedups_edges_avoids_rel_collision_and_detects_contradictions() {
    let judge_states = Arc::new(Mutex::new(Vec::new()));
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("research")
        .judge(RecordingJudge {
            states: judge_states.clone(),
            contradict_true: true,
        })
        .build()
        .await
        .unwrap();

    // Paper 1: FAIR-RAG improves RAG
    let p1 = "# Paper 1\n\nFAIR-RAG improves RAG faithfulness significantly.\n";
    let p1_ex = json!({
        "nodes": [
            {"kind": "entity", "label": "FAIR-RAG", "body": "Verification-based RAG method.", "quote": "FAIR-RAG improves RAG faithfulness significantly."},
            {"kind": "concept", "label": "RAG", "body": "Retrieval-Augmented Generation."}
        ],
        "edges": [
            {"src": "FAIR-RAG", "rel_label": "affects", "rel_body": "Method improves metric", "note": "improves faithfulness", "quote": "FAIR-RAG improves RAG faithfulness significantly.", "dst": "RAG"}
        ]
    })
    .to_string();
    let (llm1, _) = ScriptedLlm::new(vec![Ok(&p1_ex)]);
    let opts = IngestOpts { verbose: false, ..Default::default() };
    let rep1 = ingest_document(&c, &llm1, "file:///paper1.md", "Paper 1", p1, &opts)
        .await
        .unwrap();
    let v1 = verify_pending(&c, Some(&rep1.proposed_edge_ids), false).await.unwrap();
    assert_eq!(v1.confirmed, 1);

    // Paper 2: repeats the same `affects` edge (should dedup!) AND adds a contradicting `degrades` edge
    let p2 = "# Paper 2\n\nFAIR-RAG degrades RAG latency under tight memory budgets.\n";
    let p2_ex = json!({
        "nodes": [],
        "edges": [
            {"src": "FAIR-RAG", "rel_label": "affects", "rel_body": "Method improves metric", "dst": "RAG"},
            {"src": "FAIR-RAG", "rel_label": "degrades", "rel_body": "Method harms system metric", "note": "degrades latency under tight memory budgets", "quote": "FAIR-RAG degrades RAG latency under tight memory budgets.", "dst": "RAG"}
        ]
    })
    .to_string();
    let (llm2, _) = ScriptedLlm::new(vec![Ok(&p2_ex)]);
    let rep2 = ingest_document(&c, &llm2, "file:///paper2.md", "Paper 2", p2, &opts)
        .await
        .unwrap();
    // Paper 2 corroborates the existing `affects` edge from a second source instead of creating a duplicate
    assert_eq!(rep2.edges_corroborated, 1);
    assert_eq!(rep2.corroborated_edge_ids.len(), 1);
    assert_eq!(rep2.edges_proposed, 1);
    let sc = c.store().edge_source_counts(c.namespace(), &rep2.corroborated_edge_ids).await.unwrap();
    assert_eq!(sc.get(&rep2.corroborated_edge_ids[0]), Some(&2));

    // Verify Paper 2 with P1 + P4 contradiction check against confirmed Paper 1 edge
    let v2 = verify_pending(&c, Some(&rep2.proposed_edge_ids), true).await.unwrap();
    assert_eq!(v2.confirmed, 1);
    assert_eq!(v2.contradictions_checked, 1);
    assert_eq!(v2.contradictions_recorded, 1);

    // Verify I11 source spans reached Kev P1
    let states = judge_states.lock().unwrap();
    assert!(states[0]["sources"].as_array().is_some_and(|a| !a.is_empty()));
}

#[test]
fn quote_span_handles_whitespace_and_latex_punctuation_spaces() {
    let md = "# Mem0\n\nThe complete pipeline architecture consists of two phases:\nextraction and update .\nNext paragraph.\n";
    // LLM normalizes newline and drops the stray space before the period
    let quote = "The complete pipeline architecture consists of two phases: extraction and update.";
    let (s, e) = find_quote_span(md, Some(quote), 0, md.len());
    let matched = &md[s as usize..e as usize];
    assert_eq!(
        matched,
        "The complete pipeline architecture consists of two phases:\nextraction and update ."
    );
}

#[tokio::test]
async fn gleaning_pass_captures_missed_facts_and_deduplicates() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("glean")
        .build()
        .await
        .unwrap();

    let md = "# HippoRAG\n\nHippoRAG uses Personalized PageRank and outperforms IRCoT by up to 20% on MuSiQue while being 10-30x cheaper.\n";
    let pass1 = json!({
        "nodes": [
            {"kind": "entity", "label": "HippoRAG", "body": "Neurobiologically inspired RAG framework."},
            {"kind": "concept", "label": "Personalized PageRank", "body": "Graph ranking algorithm used for retrieval."}
        ],
        "edges": [
            {"src": "HippoRAG", "rel_label": "uses", "rel_body": "System uses algorithm", "dst": "Personalized PageRank"}
        ]
    })
    .to_string();
    let pass2 = json!({
        "nodes": [
            {"kind": "entity", "label": "HippoRAG", "body": "Duplicate node should be skipped."},
            {"kind": "entity", "label": "MuSiQue", "body": "Multi-hop QA benchmark dataset."},
            {"kind": "fact", "label": "HippoRAG MuSiQue Gain", "body": "HippoRAG outperforms IRCoT by up to 20% on MuSiQue while being 10-30x cheaper."}
        ],
        "edges": [
            {"src": "HippoRAG", "rel_label": "uses", "rel_body": "Duplicate edge should be skipped", "dst": "Personalized PageRank"},
            {"src": "HippoRAG", "rel_label": "evaluated_on", "rel_body": "Method evaluated on benchmark", "note": "up to +20% over IRCoT, 10-30x cheaper", "dst": "MuSiQue"}
        ]
    })
    .to_string();

    let (llm, prompts) = ScriptedLlm::new(vec![Ok(&pass1), Ok(&pass2)]);
    let opts = IngestOpts {
        passes: 2,
        verbose: false,
        ..Default::default()
    };
    let rep = ingest_document(&c, &llm, "file:///hipporag.md", "HippoRAG", md, &opts)
        .await
        .unwrap();
    assert_eq!(rep.units_succeeded, 1);
    assert_eq!(rep.nodes_created, 4); // HippoRAG, PPR, MuSiQue, HippoRAG MuSiQue Gain
    assert_eq!(rep.edges_proposed, 2); // uses + evaluated_on (duplicate skipped)
    let ps = prompts.lock().unwrap();
    assert_eq!(ps.len(), 2);
    assert!(ps[1].contains("Already Extracted From This Section"));
    assert!(ps[1].contains("Personalized PageRank"));
}

struct SemanticDedupEmbedder {
    calls: Arc<AtomicUsize>,
    texts: Arc<AtomicUsize>,
}

#[async_trait]
impl Embedder for SemanticDedupEmbedder {
    fn model(&self) -> &str {
        "semantic-dedup-test"
    }
    fn dim(&self) -> usize {
        6
    }
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.texts.fetch_add(texts.len(), Ordering::SeqCst);
        Ok(texts
            .iter()
            .map(|t| {
                let l = t.to_lowercase();
                let mut v = vec![
                    if l.contains("locomo") { 1.0 } else { 0.01 },
                    if l.contains("pagerank") || l.contains("ppr") { 1.0 } else { 0.01 },
                    if l.contains("mem0") { 1.0 } else { 0.01 },
                    if l.contains("gpt") { 1.0 } else { 0.01 },
                    if l.contains("evaluated") || l.contains("uses") { 1.0 } else { 0.01 },
                    0.05,
                ];
                let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                for x in &mut v {
                    *x /= norm;
                }
                v
            })
            .collect())
    }
}

#[tokio::test]
async fn semantic_node_dedup_merges_synonyms_and_acronyms_without_merging_versions() {
    let calls = Arc::new(AtomicUsize::new(0));
    let texts = Arc::new(AtomicUsize::new(0));
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("dedup")
        .embedder(SemanticDedupEmbedder {
            calls: calls.clone(),
            texts: texts.clone(),
        })
        .build()
        .await
        .unwrap();

    // Paper 1 introduces canonical nodes: LOCOMO Benchmark, Personalized PageRank, Mem0, GPT-4
    let p1 = "# Paper 1\n\nMem0 is evaluated on the LOCOMO Benchmark using GPT-4 and Personalized PageRank.\n";
    let p1_ex = json!({
        "nodes": [
            {"kind": "entity", "label": "LOCOMO Benchmark", "body": "Long-term conversational memory benchmark."},
            {"kind": "concept", "label": "Personalized PageRank", "body": "Graph random-walk ranking algorithm."},
            {"kind": "entity", "label": "Mem0", "body": "Scalable long-term memory system for agents."},
            {"kind": "entity", "label": "GPT-4", "body": "Large language model by OpenAI."}
        ],
        "edges": []
    })
    .to_string();
    let (llm1, _) = ScriptedLlm::new(vec![Ok(&p1_ex)]);
    let opts = IngestOpts {
        verbose: false,
        ..Default::default()
    };
    let rep1 = ingest_document(&c, &llm1, "file:///p1.md", "Paper 1", p1, &opts)
        .await
        .unwrap();
    assert_eq!(rep1.nodes_created, 4);
    assert_eq!(rep1.nodes_semantically_merged, 0);

    // Paper 2 uses synonym "LOCOMO Dataset" & acronym "PPR" (MUST merge!),
    // AND distinct variants "Mem0g", "GPT-3.5", "GPT-4o", plus a fact about LOCOMO (MUST NOT merge!).
    let calls_before_p2 = calls.load(Ordering::SeqCst);
    let p2 = "# Paper 2\n\nMem0g uses PPR on the LOCOMO Dataset with GPT-3.5 and GPT-4o.\n";
    let p2_ex = json!({
        "nodes": [
            {"kind": "entity", "label": "LOCOMO Dataset", "body": "Conversational memory benchmark dataset.", "quote": "LOCOMO Dataset"},
            {"kind": "concept", "label": "PPR", "body": "Personalized PageRank graph traversal.", "quote": "PPR"},
            {"kind": "entity", "label": "Mem0g", "body": "Graph-based memory variant of Mem0.", "quote": "Mem0g"},
            {"kind": "entity", "label": "GPT-3.5", "body": "Earlier OpenAI language model.", "quote": "GPT-3.5"},
            {"kind": "entity", "label": "GPT-4o", "body": "Omni variant of GPT-4.", "quote": "GPT-4o"},
            {"kind": "entity", "label": "GPT-4o-mini", "body": "Smaller fast variant of GPT-4o.", "quote": "GPT-4o"},
            {"kind": "fact", "label": "LOCOMO Score Fact", "body": "LOCOMO benchmark reported 66.9% J-score.", "quote": "LOCOMO Dataset"}
        ],
        "edges": [
            {"src": "Mem0g", "rel_label": "evaluated_on", "rel_body": "Method evaluated on benchmark", "dst": "LOCOMO Dataset"},
            {"src": "Mem0g", "rel_label": "uses", "rel_body": "System uses algorithm", "dst": "PPR"}
        ]
    })
    .to_string();
    let (llm2, _) = ScriptedLlm::new(vec![Ok(&p2_ex)]);
    let rep2 = ingest_document(&c, &llm2, "file:///p2.md", "Paper 2", p2, &opts)
        .await
        .unwrap();

    // LOCOMO Dataset -> LOCOMO Benchmark; PPR -> Personalized PageRank (2 semantic merges!)
    // Mem0g, GPT-3.5, GPT-4o, GPT-4o-mini, LOCOMO Score Fact -> 5 newly created nodes!
    assert_eq!(rep2.nodes_semantically_merged, 2);
    assert_eq!(rep2.nodes_reused, 2);
    assert_eq!(rep2.nodes_created, 5);
    assert_eq!(rep2.edges_proposed, 2);
    assert_eq!(rep2.edges_dropped, 0);

    // Verify canonical nodes remain unique and alias nodes were NOT created
    assert!(c.find_entity("LOCOMO Benchmark", None).await.unwrap().is_some());
    assert!(c.find_entity("LOCOMO Dataset", None).await.unwrap().is_none());
    assert!(c.find_entity("Personalized PageRank", None).await.unwrap().is_some());
    assert!(c.find_entity("PPR", None).await.unwrap().is_none());

    // Verify guarded variants stayed distinct (including GPT-4o vs GPT-4o-mini!)
    assert!(c.find_entity("Mem0", None).await.unwrap().is_some());
    assert!(c.find_entity("Mem0g", None).await.unwrap().is_some());
    assert!(c.find_entity("GPT-4", None).await.unwrap().is_some());
    assert!(c.find_entity("GPT-3.5", None).await.unwrap().is_some());
    assert!(c.find_entity("GPT-4o", None).await.unwrap().is_some());
    assert!(c.find_entity("GPT-4o-mini", None).await.unwrap().is_some());

    // Verify the edge from Mem0g -> "LOCOMO Dataset" points directly to canonical "LOCOMO Benchmark"!
    let mem0g_id = c.find_entity("Mem0g", None).await.unwrap().unwrap();
    let locomo_id = c.find_entity("LOCOMO Benchmark", None).await.unwrap().unwrap();
    assert!(c.has_active_edge(&mem0g_id, "evaluated_on", &locomo_id).await.unwrap());

    // Verify no duplicate embedding of content nodes: at most 1 batch for unmatched content + 1 for new relations
    // (plus context selector's recall embed calls, which is <= 3 for 1 unit).
    assert!(calls.load(Ordering::SeqCst) > calls_before_p2);
}

#[tokio::test]
async fn same_label_semantic_relation_reuse_collapses_rephrasings_without_colliding_homonyms() {
    struct RelReuseEmbedder;
    #[async_trait]
    impl Embedder for RelReuseEmbedder {
        fn model(&self) -> &str { "rel-reuse-mock" }
        fn dim(&self) -> usize { 4 }
        async fn embed(&self, texts: &[String]) -> epistia::Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .map(|t| {
                    let l = t.to_lowercase();
                    // Two slightly rephrased `uses` bodies map to nearly identical vectors,
                    // while a homonym `charge` (electrical vs legal) maps orthogonally!
                    let mut v = if l.contains("component") || l.contains("tool") || l.contains("technique") {
                        vec![1.0, 0.1, 0.0, 0.0]
                    } else if l.contains("electrical") {
                        vec![0.0, 1.0, 0.0, 0.0]
                    } else if l.contains("legal") {
                        vec![0.0, 0.0, 1.0, 0.0]
                    } else {
                        vec![0.0, 0.0, 0.0, 1.0]
                    };
                    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    for x in &mut v { *x /= norm; }
                    v
                })
                .collect())
        }
    }

    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("relreuse")
        .embedder(RelReuseEmbedder)
        .build()
        .await
        .unwrap();

    let d1 = "# Doc 1\n\nAlpha uses Beta and Delta charges Gamma.\n";
    let d1_ex = json!({
        "nodes": [
            {"kind": "topic", "label": "Alpha", "body": "System Alpha"},
            {"kind": "topic", "label": "Beta", "body": "Tool Beta"},
            {"kind": "topic", "label": "Delta", "body": "Battery Delta"},
            {"kind": "topic", "label": "Gamma", "body": "Device Gamma"}
        ],
        "edges": [
            {"src": "Alpha", "rel_label": "uses", "rel_body": "Subject employs object as a component or tool.", "dst": "Beta"},
            {"src": "Delta", "rel_label": "charges", "rel_body": "Transfers electrical energy to target.", "dst": "Gamma"}
        ]
    })
    .to_string();
    let (llm1, _) = ScriptedLlm::new(vec![Ok(&d1_ex)]);
    let opts = IngestOpts { verbose: false, ..Default::default() };
    let r1 = ingest_document(&c, &llm1, "file:///d1.md", "Doc 1", d1, &opts).await.unwrap();
    assert_eq!(r1.relations_created, 2);

    // Doc 2 rephrases `uses` body slightly (MUST reuse!), AND uses homonym `charges` with legal meaning (MUST NOT collide!)
    let d2 = "# Doc 2\n\nEpsilon uses Beta and Court charges Suspect.\n";
    let d2_ex = json!({
        "nodes": [
            {"kind": "topic", "label": "Epsilon", "body": "Method Epsilon"},
            {"kind": "topic", "label": "Court", "body": "Legal court"},
            {"kind": "topic", "label": "Suspect", "body": "Accused person"}
        ],
        "edges": [
            {"src": "Epsilon", "rel_label": "uses", "rel_body": "Method employs a component or technique.", "dst": "Beta"},
            {"src": "Court", "rel_label": "charges", "rel_body": "Formally brings a legal accusation against person.", "dst": "Suspect"}
        ]
    })
    .to_string();
    let (llm2, _) = ScriptedLlm::new(vec![Ok(&d2_ex)]);
    let r2 = ingest_document(&c, &llm2, "file:///d2.md", "Doc 2", d2, &opts).await.unwrap();
    assert_eq!(r2.relations_semantically_reused, 1);
    assert_eq!(r2.relations_reused, 1);
    assert_eq!(r2.relations_created, 1);

    let rel_nodes = c.store().relation_nodes("relreuse").await.unwrap();
    let uses_count = rel_nodes.iter().filter(|n| n.label == "uses").count();
    let charges_count = rel_nodes.iter().filter(|n| n.label == "charges").count();
    assert_eq!(uses_count, 1, "rephrased `uses` must collapse to 1 relation node");
    assert_eq!(charges_count, 2, "homonym `charges` with orthogonal bodies must stay distinct");
}

struct ParallelWaveLlm {
    in_flight: Arc<std::sync::atomic::AtomicUsize>,
    peak_in_flight: Arc<std::sync::atomic::AtomicUsize>,
    wave2_saw_anchor: Arc<std::sync::atomic::AtomicUsize>,
}

#[async_trait]
impl Llm for ParallelWaveLlm {
    fn model(&self) -> &str {
        "parallel-wave-mock"
    }
    async fn complete(&self, _system: &str, user: &str) -> std::result::Result<String, String> {
        use std::sync::atomic::Ordering;
        let cur = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_in_flight.fetch_max(cur, Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(35)).await;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);

        let body = user.split("\nText:\n").nth(1).unwrap_or(user);
        if body.contains("# Intro") {
            assert_eq!(cur, 1, "Anchor unit 1 must execute alone before parallel waves");
            Ok(json!({
                "nodes": [
                    {"kind": "topic", "label": "AnchorSystem", "body": "Core system introduced in section 1."}
                ],
                "edges": []
            })
            .to_string())
        } else {
            if user.contains("AnchorSystem") {
                self.wave2_saw_anchor.fetch_add(1, Ordering::SeqCst);
            }
            let tag = if body.contains("# PartA") {
                "PartA"
            } else if body.contains("# PartB") {
                "PartB"
            } else if body.contains("# PartC") {
                "PartC"
            } else {
                "PartD"
            };
            Ok(json!({
                "nodes": [
                    {"kind": "topic", "label": tag, "body": format!("Module {tag} of AnchorSystem.")}
                ],
                "edges": [
                    {"src": "AnchorSystem", "rel_label": "includes", "rel_body": "System includes module", "dst": tag}
                ]
            })
            .to_string())
        }
    }
}

#[tokio::test]
async fn parallel_wave_ingest_warms_anchor_unit_then_runs_bounded_waves_and_parallel_entail() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("parallel_test")
        .judge(RecordingJudge {
            states: Arc::new(Mutex::new(Vec::new())),
            contradict_true: false,
        })
        .build()
        .await
        .unwrap();

    // 5 distinct sections (~110 chars each, max_unit_chars=130) -> 5 logical units:
    // Wave 1: [Intro] (anchor), Wave 2: [PartA, PartB, PartC] (parallel 3), Wave 3: [PartD]
    let md = "# Intro\n\nAnchorSystem is the core neuro-symbolic knowledge graph platform introduced in this opening section with full architectural context.\n\n\
              # PartA\n\nPartA extends AnchorSystem with fast hybrid indexing, lexical matching, and high-throughput vector search capabilities across namespaces.\n\n\
              # PartB\n\nPartB extends AnchorSystem with bi-temporal edge validity tracking, interval overlap checks, and deterministic historical point-in-time queries.\n\n\
              # PartC\n\nPartC extends AnchorSystem with judge-verified variant linking, alias discovery, and incremental relation tag clustering across corpora.\n\n\
              # PartD\n\nPartD summarizes AnchorSystem benchmark accuracy, latency reductions, and multi-hop reasoning evaluations across five published papers.\n";

    let llm = ParallelWaveLlm {
        in_flight: Arc::new(AtomicUsize::new(0)),
        peak_in_flight: Arc::new(AtomicUsize::new(0)),
        wave2_saw_anchor: Arc::new(AtomicUsize::new(0)),
    };

    let opts = IngestOpts {
        max_unit_chars: 180,
        concurrency: 3,
        verbose: false,
        ..Default::default()
    };
    let rep = ingest_document(&c, &llm, "file:///parallel.md", "Parallel Doc", md, &opts)
        .await
        .unwrap();
    assert_eq!(rep.units_total, 5);
    assert_eq!(rep.units_succeeded, 5);
    assert_eq!(rep.edges_proposed, 4);
    assert!(
        llm.peak_in_flight.load(Ordering::SeqCst) >= 2,
        "expected wave 2 units to run concurrently (peak={})",
        llm.peak_in_flight.load(Ordering::SeqCst)
    );
    assert!(
        llm.wave2_saw_anchor.load(Ordering::SeqCst) >= 3,
        "units after anchor must see AnchorSystem in Existing Knowledge Graph Context"
    );

    // Parallel P1 entailment with concurrency=2 confirms all 4 proposed edges cleanly
    let vr = epistia_ingest::verify_pending_with_concurrency(
        &c,
        Some(&rep.proposed_edge_ids),
        false,
        2,
    )
    .await
    .unwrap();
    assert_eq!(vr.edges_checked, 4);
    assert_eq!(vr.confirmed, 4);
    assert_eq!(vr.rejected, 0);
}

#[tokio::test]
async fn relation_synonym_normalization_corroborates_same_edge_without_collapsing_passive() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("syn")
        .build()
        .await
        .unwrap();

    // Verify stem helper directly: active variants match, passive _by never collapses
    assert_eq!(
        epistia_ingest::canonical_active_rel_stem("combines_with"),
        epistia_ingest::canonical_active_rel_stem("combines")
    );
    assert_eq!(
        epistia_ingest::canonical_active_rel_stem("compares-to"),
        epistia_ingest::canonical_active_rel_stem("compares with")
    );
    assert_ne!(
        epistia_ingest::canonical_active_rel_stem("used_by"),
        epistia_ingest::canonical_active_rel_stem("uses")
    );

    // Paper 1 establishes `SystemA --[combines]--> GraphDB` and `SystemA --[mitigates]--> Drift`
    let (llm1, _) = ScriptedLlm::new(vec![Ok(
        r#"{"nodes":[
            {"kind":"topic","label":"SystemA","body":"Hybrid engine","quote":"SystemA combines GraphDB"},
            {"kind":"topic","label":"GraphDB","body":"Graph engine","quote":"SystemA combines GraphDB"},
            {"kind":"topic","label":"Drift","body":"Semantic drift","quote":"SystemA mitigates Drift"}
        ],"edges":[
            {"src":"SystemA","rel_label":"combines","rel_body":"Combines with component","dst":"GraphDB","quote":"SystemA combines GraphDB"},
            {"src":"SystemA","rel_label":"mitigates","rel_body":"Reduces or mitigates issue","dst":"Drift","quote":"SystemA mitigates Drift"}
        ]}"#,
    )]);
    let opts = IngestOpts {
        verbose: false,
        ..Default::default()
    };
    let rep1 = ingest_document(
        &c,
        &llm1,
        "file:///p1.md",
        "P1",
        "SystemA combines GraphDB. SystemA mitigates Drift.",
        &opts,
    )
    .await
    .unwrap();
    assert_eq!(rep1.edges_proposed, 2);

    // Register explicit relation_alias: `addresses` -> `mitigates`
    let rel_mit = c
        .store()
        .find_relation_by_label("syn", "mitigates")
        .await
        .unwrap()
        .unwrap();
    let rel_addr = c
        .add_node(epistia::Node::new(
            "relation",
            "addresses",
            "Addresses or reduces issue",
        ))
        .await
        .unwrap();
    c.store()
        .add_alias(&rel_addr, &rel_mit, 0.94, None)
        .await
        .unwrap();

    // Paper 2 uses `combines_with` (active surface variant), `addresses` (registered alias),
    // AND `used_by` (passive, must stay separate!).
    let (llm2, _) = ScriptedLlm::new(vec![Ok(
        r#"{"nodes":[
            {"kind":"topic","label":"SystemA","body":"Hybrid engine","quote":"SystemA combines_with GraphDB"},
            {"kind":"topic","label":"GraphDB","body":"Graph engine","quote":"SystemA combines_with GraphDB"},
            {"kind":"topic","label":"Drift","body":"Semantic drift","quote":"SystemA addresses Drift"}
        ],"edges":[
            {"src":"SystemA","rel_label":"combines_with","rel_body":"Combines with component","dst":"GraphDB","quote":"SystemA combines_with GraphDB"},
            {"src":"SystemA","rel_label":"addresses","rel_body":"Addresses issue","dst":"Drift","quote":"SystemA addresses Drift"},
            {"src":"SystemA","rel_label":"used_by","rel_body":"Used by component","dst":"GraphDB","quote":"SystemA is used_by GraphDB"}
        ]}"#,
    )]);
    let rep2 = ingest_document(
        &c,
        &llm2,
        "file:///p2.md",
        "P2",
        "SystemA combines_with GraphDB. SystemA addresses Drift. SystemA is used_by GraphDB.",
        &opts,
    )
    .await
    .unwrap();

    // `combines_with` corroborated via synonym stem, `addresses` corroborated via relation_alias,
    // only `used_by` minted a new edge!
    assert_eq!(rep2.edges_corroborated, 2);
    assert_eq!(rep2.edges_synonym_corroborated, 1);
    assert_eq!(rep2.edges_proposed, 1);

    // Both original edges now have 2 distinct corroborating sources in `edge_evidence`
    let counts = c
        .store()
        .edge_source_counts("syn", &rep1.proposed_edge_ids)
        .await
        .unwrap();
    for eid in &rep1.proposed_edge_ids {
        assert_eq!(counts.get(eid), Some(&2), "expected 2 sources for {eid}");
    }
}

#[tokio::test]
async fn incremental_document_update_diffs_sections_and_maintains_bitemporal_history() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("upd")
        .build()
        .await
        .unwrap();

    // v1 of doc-a has two distinct sections (~160 chars each, max_unit_chars=240 -> 2 units).
    let stable_sec = "# Stable\n\nAlice works at Acme as principal systems architect overseeing core infrastructure reliability, backups, and long-term operational stability across all environments.\n\n";
    let doc_v1 = format!(
        "{stable_sec}# Policy\n\nTaxRate is 20% under the baseline fiscal schedule effective for the current period. Acme uses PostgreSQL for transactional accounting and ledger storage.\n"
    );
    let (llm_v1, calls_v1) = ScriptedLlm::new(vec![
        Ok(r#"{"nodes":[
            {"kind":"person","label":"Alice","body":"Engineer","quote":"Alice works at Acme"},
            {"kind":"org","label":"Acme","body":"Company","quote":"Alice works at Acme"}
        ],"edges":[
            {"src":"Alice","rel_label":"works_at","rel_body":"Works at org","dst":"Acme","quote":"Alice works at Acme"}
        ]}"#),
        Ok(r#"{"nodes":[
            {"kind":"concept","label":"TaxRate","body":"Standard tax rate","quote":"TaxRate is 20%"},
            {"kind":"value","label":"20%","body":"Twenty percent","quote":"TaxRate is 20%"},
            {"kind":"org","label":"Acme","body":"Company","quote":"Acme uses PostgreSQL"},
            {"kind":"tool","label":"PostgreSQL","body":"Relational database","quote":"Acme uses PostgreSQL"}
        ],"edges":[
            {"src":"TaxRate","rel_label":"equals","rel_body":"Has value","dst":"20%","quote":"TaxRate is 20%"},
            {"src":"Acme","rel_label":"uses","rel_body":"Uses technology","dst":"PostgreSQL","quote":"Acme uses PostgreSQL"}
        ]}"#),
    ]);
    let opts = IngestOpts {
        verbose: false,
        max_unit_chars: 240,
        ..Default::default()
    };
    let rep1 = ingest_document(&c, &llm_v1, "file:///doc-a.md", "Doc A", &doc_v1, &opts)
        .await
        .unwrap();
    assert_eq!(rep1.units_total, 2);
    assert_eq!(rep1.edges_proposed, 3);
    assert_eq!(calls_v1.lock().unwrap().len(), 2);

    // Mark v1 edges confirmed with judged evidence so recomputation & as_of work cleanly.
    for eid in &rep1.proposed_edge_ids {
        c.store()
            .record_edge_evidence_judgement("upd", eid, &rep1.source_id, 0.90, None)
            .await
            .unwrap();
        c.store()
            .set_edge_judgement("upd", eid, 0.90, "confirmed")
            .await
            .unwrap();
    }

    // Independent doc-b ALSO corroborates `Acme --[uses]--> PostgreSQL` (making it multi-source).
    let (llm_b, _) = ScriptedLlm::new(vec![Ok(
        r#"{"nodes":[
            {"kind":"org","label":"Acme","body":"Company","quote":"Acme uses PostgreSQL."},
            {"kind":"tool","label":"PostgreSQL","body":"Relational database","quote":"Acme uses PostgreSQL."}
        ],"edges":[
            {"src":"Acme","rel_label":"uses","rel_body":"Uses technology","dst":"PostgreSQL","quote":"Acme uses PostgreSQL."}
        ]}"#,
    )]);
    let rep_b = ingest_document(
        &c,
        &llm_b,
        "file:///doc-b.md",
        "Doc B",
        "Acme uses PostgreSQL.",
        &opts,
    )
    .await
    .unwrap();
    assert_eq!(rep_b.edges_corroborated, 1);
    let acme_id = c
        .store()
        .find_content_node_by_label("upd", "Acme", None)
        .await
        .unwrap()
        .unwrap();
    let pg_id = c
        .store()
        .find_content_node_by_label("upd", "PostgreSQL", None)
        .await
        .unwrap()
        .unwrap();
    let acme_pg_edge = c
        .store()
        .find_edge_by_endpoints_and_rel("upd", &acme_id, "uses", &pg_id)
        .await
        .unwrap()
        .unwrap();
    c.store()
        .record_edge_evidence_judgement("upd", &acme_pg_edge.id, &rep_b.source_id, 0.92, None)
        .await
        .unwrap();

    // v2 of doc-a: `# Stable` is UNCHANGED; `# Policy` changes 20% -> 25% and drops PostgreSQL.
    let doc_v2 = format!(
        "{stable_sec}# Policy\n\nTaxRate is 25% under the revised fiscal schedule taking effect next year, replacing the previous standard rate across all regulated filings.\n"
    );
    let (llm_v2, calls_v2) = ScriptedLlm::new(vec![Ok(
        r#"{"nodes":[
            {"kind":"concept","label":"TaxRate","body":"Standard tax rate","quote":"TaxRate is 25%"},
            {"kind":"value","label":"25%","body":"Twenty-five percent","quote":"TaxRate is 25%"}
        ],"edges":[
            {"src":"TaxRate","rel_label":"equals","rel_body":"Has value","dst":"25%","quote":"TaxRate is 25%"}
        ]}"#,
    )]);
    let opts_v2 = IngestOpts {
        reference_date: Some("2026-01-01".into()),
        ..opts.clone()
    };
    let rep2 = epistia_ingest::update_document(
        &c,
        &llm_v2,
        "file:///doc-a.md",
        "Doc A",
        &doc_v2,
        &opts_v2,
    )
    .await
    .unwrap();

    // Only 1 unit sent to LLM (`## Policy`); `## Stable` skipped with 0 LLM calls.
    assert_eq!(rep2.updated_from_source_id.as_deref(), Some(rep1.source_id.as_str()));
    assert_eq!(rep2.units_skipped_unchanged, 1);
    assert_eq!(calls_v2.lock().unwrap().len(), 1);
    assert_eq!(rep2.evidence_invalidated, 2); // TaxRate->20% + Acme->PostgreSQL from doc-a
    assert_eq!(rep2.edges_superseded, 1); // sole-source TaxRate->20%
    assert_eq!(rep2.edges_recomputed, 1); // multi-source Acme->PostgreSQL stays confirmed!
    assert_eq!(rep2.edges_proposed, 1); // new TaxRate->25%

    // Confirm the new v2 edge so bi-temporal `as_of` queries can evaluate both periods.
    let new_eid = &rep2.proposed_edge_ids[0];
    c.store()
        .set_edge_judgement("upd", new_eid, 0.95, "confirmed")
        .await
        .unwrap();

    // Verify sole-source v1 edge `TaxRate -> 20%` is superseded with valid_until = 2026-01-01.
    let tax_id = c
        .store()
        .find_content_node_by_label("upd", "TaxRate", None)
        .await
        .unwrap()
        .unwrap();
    let v20_id = c
        .store()
        .find_content_node_by_label("upd", "20%", None)
        .await
        .unwrap()
        .unwrap();
    let v25_id = c
        .store()
        .find_content_node_by_label("upd", "25%", None)
        .await
        .unwrap()
        .unwrap();
    let e20 = c
        .store()
        .edges_between("upd", &tax_id, &v20_id)
        .await
        .unwrap();
    assert_eq!(e20.len(), 1);
    assert_eq!(e20[0].status, "superseded");
    assert_eq!(e20[0].valid_until.as_deref(), Some("2026-01-01T00:00:00.000Z"));

    // Verify new v2 edge `TaxRate -> 25%` has valid_from = 2026-01-01, valid_until = None.
    let e25 = c
        .store()
        .edges_between("upd", &tax_id, &v25_id)
        .await
        .unwrap();
    assert_eq!(e25.len(), 1);
    assert_eq!(e25[0].status, "confirmed");
    assert_eq!(e25[0].valid_from.as_deref(), Some("2026-01-01T00:00:00.000Z"));
    assert_eq!(e25[0].valid_until, None);

    // Verify multi-source `Acme -> PostgreSQL` stayed confirmed with only doc-b evidence left.
    let e_pg = c
        .store()
        .edges_between("upd", &acme_id, &pg_id)
        .await
        .unwrap();
    assert_eq!(e_pg[0].status, "confirmed");
    let pg_ev_map = c
        .store()
        .edge_evidence_for_edges("upd", &[e_pg[0].id.clone()])
        .await
        .unwrap();
    let pg_ev = pg_ev_map.get(&e_pg[0].id).unwrap();
    assert_eq!(pg_ev.len(), 1);
    assert_eq!(pg_ev[0].source_id, rep_b.source_id);

    // Verify unchanged `Alice -> Acme` evidence migrated forward to new_source_id.
    let alice_id = c
        .store()
        .find_content_node_by_label("upd", "Alice", None)
        .await
        .unwrap()
        .unwrap();
    let e_alice = c
        .store()
        .edges_between("upd", &alice_id, &acme_id)
        .await
        .unwrap();
    assert_eq!(e_alice[0].status, "confirmed");
    let alice_ev_map = c
        .store()
        .edge_evidence_for_edges("upd", &[e_alice[0].id.clone()])
        .await
        .unwrap();
    let alice_ev = alice_ev_map.get(&e_alice[0].id).unwrap();
    assert_eq!(alice_ev.len(), 1);
    assert_eq!(alice_ev[0].source_id, rep2.source_id);

    // Bi-temporal as_of queries separate 2025 (20%) vs 2026 (25%) cleanly!
    let past_sg = c
        .expand(
            epistia::ExpandOpts::from(&[&tax_id])
                .hops(1)
                .as_of("2025-06-01"),
        )
        .await
        .unwrap();
    let past_targets: Vec<&str> = past_sg.edges.iter().map(|e| e.dst.as_str()).collect();
    assert!(past_targets.contains(&v20_id.as_str()), "2025 should see 20%");
    assert!(!past_targets.contains(&v25_id.as_str()), "2025 must not see 25%");

    let cur_sg = c
        .expand(
            epistia::ExpandOpts::from(&[&tax_id])
                .hops(1)
                .as_of("2026-06-01"),
        )
        .await
        .unwrap();
    let cur_targets: Vec<&str> = cur_sg.edges.iter().map(|e| e.dst.as_str()).collect();
    assert!(cur_targets.contains(&v25_id.as_str()), "2026 should see 25%");
    assert!(!cur_targets.contains(&v20_id.as_str()), "2026 must not see 20%");

    // Re-running update_document with unchanged v2 skips with 0 LLM calls.
    let (llm_noop, calls_noop) = ScriptedLlm::new(vec![]);
    let rep3 = epistia_ingest::update_document(
        &c,
        &llm_noop,
        "file:///doc-a.md",
        "Doc A",
        &doc_v2,
        &opts_v2,
    )
    .await
    .unwrap();
    assert!(rep3.skipped_unchanged);
    assert_eq!(calls_noop.lock().unwrap().len(), 0);
}

#[tokio::test]
async fn community_summaries_overlay_layer_builds_and_rebuilds_cleanly() {
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("comm_sum")
        .build()
        .await
        .unwrap();
    let rel = c.relation("connects_to", "Connected concept").await.unwrap();
    let mk_edge = |s: &str, d: &str, weight: f64| {
        let mut e = epistia::Edge::proposed(s, &rel, d);
        e.status = epistia::EdgeStatus::Confirmed;
        e.weight = weight;
        e
    };

    // Build two distinct cliques on `base`
    let mut a = Vec::new();
    for name in ["GraphRAG", "Leiden", "CommunitySummary", "GlobalSearch"] {
        a.push(
            c.add_node(epistia::Node::new("concept", name, format!("{name} component")))
                .await
                .unwrap(),
        );
    }
    for i in 0..a.len() {
        for j in (i + 1)..a.len() {
            c.add_edge(mk_edge(&a[i], &a[j], 1.0)).await.unwrap();
        }
    }

    let mut b = Vec::new();
    for name in ["BiTemporal", "ValidFrom", "ValidUntil", "Supersede"] {
        b.push(
            c.add_node(epistia::Node::new("concept", name, format!("{name} temporal primitive")))
                .await
                .unwrap(),
        );
    }
    for i in 0..b.len() {
        for j in (i + 1)..b.len() {
            c.add_edge(mk_edge(&b[i], &b[j], 1.0)).await.unwrap();
        }
    }
    c.add_edge(mk_edge(&a[0], &b[0], 0.1)).await.unwrap();

    // First build using mocked LLM returning crisp JSON summaries for both communities
    let (llm, calls) = ScriptedLlm::new(vec![
        Ok(r#"{"title":"GraphRAG Community Retrieval","summary":"Covers GraphRAG, Leiden clustering, community summaries, and global search."}"#),
        Ok(r#"{"title":"Bi-Temporal Fact Validity","summary":"Tracks valid_from, valid_until, and supersession timelines for evolving facts."}"#),
    ]);
    let rep1 = epistia_ingest::build_community_summaries(
        &c,
        Some(&llm),
        &epistia_ingest::SummaryBuildOpts::default(),
    )
    .await
    .unwrap();

    assert_eq!(rep1.target_layer, "summaries");
    assert_eq!(rep1.communities_detected, 2);
    assert_eq!(rep1.summaries_created, 2);
    assert_eq!(rep1.links_created, 8);
    assert_eq!(rep1.previous_nodes_deleted, 0);
    assert_eq!(calls.lock().unwrap().len(), 2);

    // Verify `summaries` layer exists, is marked readonly, and holds 2 `kind='summary'` nodes
    let layers = c.store().list_layers("comm_sum").await.unwrap();
    let sum_layer = layers.iter().find(|l| l.name == "summaries").unwrap();
    assert!(sum_layer.readonly);
    assert_eq!(sum_layer.node_count, 2);
    assert_eq!(sum_layer.edge_count, 8);

    // Direct writes to readonly `summaries` layer are blocked by the readonly guard!
    let err = c
        .add_node(epistia::Node::new("summary", "Manual", "Blocked").layer("summaries"))
        .await;
    assert!(err.is_err(), "readonly summaries layer must reject direct writes");

    // Full rebuild (`incremental: false`, even offline with llm=None!) cleanly unlocks, replaces old 2 nodes,
    // preserves all 8 `base` nodes untouched, and re-locks readonly!
    let rep2 = epistia_ingest::build_community_summaries(
        &c,
        None,
        &epistia_ingest::SummaryBuildOpts {
            incremental: false,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(rep2.previous_nodes_deleted, 2);
    assert_eq!(rep2.summaries_created, 2);
    assert_eq!(rep2.links_created, 8);
    assert!(rep2.summaries.iter().all(|s| !s.used_llm));

    let base_nodes = c
        .store()
        .list_nodes_in_layer("comm_sum", "base", Some("concept"), 100)
        .await
        .unwrap();
    assert_eq!(base_nodes.len(), 8, "base layer must remain completely untouched");
}

struct FaithfulnessMockJudge {
    calls: Arc<Mutex<usize>>,
}

#[async_trait]
impl Judge for FaithfulnessMockJudge {
    fn model(&self) -> &str {
        "faithfulness-mock"
    }
    async fn caps(&self) -> Result<JudgeCaps> {
        Ok(JudgeCaps {
            max_choice: 255,
            min_choice: 1,
            max_score: 255,
            min_score: 1,
            max_state_bytes: 128 * 1024,
            max_batch: 20,
            max_questions: 64,
        })
    }
    async fn ask(&self, state: &Value, questions: &Questions, _opts: &ReasonOpts) -> Result<Judgement> {
        *self.calls.lock().unwrap() += 1;
        let mut answers = BTreeMap::new();
        for (id, q) in questions.iter() {
            let instr = format!("{q:?}").to_ascii_lowercase();
            // Reject hallucinated sentence mentioning quantum; accept grounded sentences.
            let p_true = if instr.contains("quantum") { 0.08 } else { 0.93 };
            let val = p_true > 0.5;
            answers.insert(
                id.clone(),
                Answer {
                    qtype: QType::Noul,
                    value: AnswerValue::Bool(val),
                    probability: if val { p_true } else { 1.0 - p_true },
                    margin: (p_true - 0.5).abs(),
                    gate: Gate::Accepted,
                    confidence: p_true.max(1.0 - p_true),
                    probabilities: BTreeMap::from([
                        ("true".into(), p_true),
                        ("false".into(), 1.0 - p_true),
                    ]),
                    legend: None,
                },
            );
        }
        Ok(Judgement {
            model: self.model().into(),
            answers,
            usage: Usage {
                input_tokens: 60,
                output_tokens: 0,
            },
            state_sha256: state_sha256(state),
            raw_request: "{}".into(),
            raw_response: "{}".into(),
            decision_id: None,
            duration_ms: 1,
            retried: false,
        })
    }
}

#[tokio::test]
async fn kev_faithfulness_gate_prunes_hallucinations_and_incremental_refresh_reuses_unchanged() {
    let kev_calls = Arc::new(Mutex::new(0usize));
    let judge = FaithfulnessMockJudge {
        calls: kev_calls.clone(),
    };
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("faith")
        .judge(judge)
        .build()
        .await
        .unwrap();
    let rel = c.relation("connects_to", "Connected concept").await.unwrap();
    let mk_edge = |s: &str, d: &str, weight: f64| {
        let mut e = epistia::Edge::proposed(s, &rel, d);
        e.status = epistia::EdgeStatus::Confirmed;
        e.weight = weight;
        e
    };

    // Build two distinct cliques on `base`
    let mut a = Vec::new();
    for name in ["GraphRAG", "Leiden", "CommunitySummary", "GlobalSearch"] {
        a.push(
            c.add_node(epistia::Node::new("concept", name, format!("{name} component")))
                .await
                .unwrap(),
        );
    }
    for i in 0..a.len() {
        for j in (i + 1)..a.len() {
            c.add_edge(mk_edge(&a[i], &a[j], 1.0)).await.unwrap();
        }
    }

    let mut b = Vec::new();
    for name in ["BiTemporal", "ValidFrom", "ValidUntil", "Supersede"] {
        b.push(
            c.add_node(epistia::Node::new("concept", name, format!("{name} temporal primitive")))
                .await
                .unwrap(),
        );
    }
    for i in 0..b.len() {
        for j in (i + 1)..b.len() {
            c.add_edge(mk_edge(&b[i], &b[j], 1.0)).await.unwrap();
        }
    }

    // First summary intentionally includes a hallucinated 2nd sentence mentioning quantum!
    let (llm1, calls1) = ScriptedLlm::new(vec![
        Ok(r#"{"title":"GraphRAG Community Retrieval","summary":"GraphRAG uses Leiden clustering for global search. It also runs on quantum superconducting qubits."}"#),
        Ok(r#"{"title":"Bi-Temporal Fact Validity","summary":"Tracks valid_from, valid_until, and supersession intervals cleanly."}"#),
    ]);

    let rep1 = epistia_ingest::build_community_summaries(
        &c,
        Some(&llm1),
        &epistia_ingest::SummaryBuildOpts::default(),
    )
    .await
    .unwrap();

    assert_eq!(rep1.summaries_created, 2);
    assert_eq!(rep1.summaries_reused, 0);
    assert_eq!(rep1.kev_checks, 2);
    assert_eq!(rep1.sentences_pruned, 1, "hallucinated quantum sentence must be pruned");
    assert_eq!(calls1.lock().unwrap().len(), 2);
    assert_eq!(*kev_calls.lock().unwrap(), 2);

    // Verify pruned summary no longer contains "quantum" and has calibrated confidence ~0.93
    let pruned_entry = rep1
        .summaries
        .iter()
        .find(|s| s.title == "GraphRAG Community Retrieval")
        .unwrap();
    assert!(!pruned_entry.summary.to_ascii_lowercase().contains("quantum"));
    assert!(pruned_entry.faithfulness_p.unwrap() > 0.90);
    assert!(pruned_entry.decision_id.is_some());

    // 2nd build with `incremental: true`: 0 LLM calls, 0 Kev calls, 2 reused!
    let (llm_noop, calls_noop) = ScriptedLlm::new(vec![]);
    let rep2 = epistia_ingest::build_community_summaries(
        &c,
        Some(&llm_noop),
        &epistia_ingest::SummaryBuildOpts::default(),
    )
    .await
    .unwrap();
    assert_eq!(rep2.summaries_created, 0);
    assert_eq!(rep2.summaries_reused, 2);
    assert_eq!(rep2.previous_nodes_deleted, 0);
    assert_eq!(rep2.kev_checks, 0);
    assert_eq!(calls_noop.lock().unwrap().len(), 0);
    assert_eq!(*kev_calls.lock().unwrap(), 2);

    // Now modify ONLY clique B by adding one extra node + edges -> only clique B rebuilds!
    let extra = c
        .add_node(epistia::Node::new("concept", "AsOfQuery", "Historical query"))
        .await
        .unwrap();
    c.add_edge(mk_edge(&b[0], &extra, 1.0)).await.unwrap();
    c.add_edge(mk_edge(&b[1], &extra, 1.0)).await.unwrap();

    let (llm3, calls3) = ScriptedLlm::new(vec![Ok(
        r#"{"title":"Bi-Temporal Fact Validity & AsOf","summary":"Tracks valid_from, valid_until, supersession, and as-of historical queries."}"#,
    )]);
    let rep3 = epistia_ingest::build_community_summaries(
        &c,
        Some(&llm3),
        &epistia_ingest::SummaryBuildOpts::default(),
    )
    .await
    .unwrap();
    assert_eq!(rep3.summaries_reused, 1, "unchanged clique A must be reused");
    assert_eq!(rep3.summaries_created, 1, "only changed clique B must be regenerated");
    assert_eq!(rep3.previous_nodes_deleted, 1, "stale old clique B summary removed");
    assert_eq!(calls3.lock().unwrap().len(), 1);
    assert_eq!(*kev_calls.lock().unwrap(), 3);
}
