#!/usr/bin/env python3
"""Build the 120-item source-grounded Epistemic KG Decision Benchmark (dataset.json).

Every excerpt is verbatim from the 5 canonical GraphRAG / AI-Memory papers:
  - P1: Edge et al. (2024), Microsoft GraphRAG (arXiv:2404.16130)
  - P2: Gutierrez et al. (2024), HippoRAG (arXiv:2405.14831)
  - P3: Guo et al. (2024), LightRAG (arXiv:2410.05779)
  - P4: Rasmussen et al. (2025), Zep / Graphiti (arXiv:2501.13956)
  - P5: Chhikara et al. (2025), Mem0 (arXiv:2504.19413)
"""
import json
from pathlib import Path

# ── Task 1: Edge Verification / Grounded Entailment (P1, 60 items: 20 true / 20 false / 20 unverifiable)
TASK1_EDGES = [
    # --- 20 ENTAILED (label="entailed") ---
    {
        "id": "E01", "label": "entailed", "paper": "arXiv:2404.16130",
        "edge": "GraphRAG --[uses_algorithm]--> Leiden",
        "claim": "GraphRAG uses the Leiden algorithm for community detection.",
        "quote": "Community detection (e.g., Leiden, Traag et al., 2019) is used to partition the graph index into groups of elements (nodes, edges, covariates) that the LLM can summarize in parallel at both indexing time and query time.",
    },
    {
        "id": "E02", "label": "entailed", "paper": "arXiv:2404.16130",
        "edge": "GraphRAG --[uses_method]--> map-reduce community summarization",
        "claim": "GraphRAG answers global queries using map-reduce processing of community summaries.",
        "quote": "Finally, GraphRAG answers queries through map-reduce processing of community summaries; in the map step, the summaries are used to provide partial answers to the query independently and in parallel, then in the reduce step, the partial answers are combined and used to generate a final global answer.",
    },
    {
        "id": "E03", "label": "entailed", "paper": "arXiv:2404.16130",
        "edge": "GraphRAG --[outperforms]--> vector RAG",
        "claim": "GraphRAG strongly outperforms vector RAG when using GPT-4 as the LLM.",
        "quote": "Results show GraphRAG strongly outperforms vector RAG when using GPT-4 as the LLM.",
    },
    {
        "id": "E04", "label": "entailed", "paper": "arXiv:2404.16130",
        "edge": "GraphRAG --[evaluated_on]--> Podcast transcripts",
        "claim": "GraphRAG was evaluated on a Podcast transcripts dataset with a 600-token window.",
        "quote": "Graph indexing with a 600 token window (explained in Section A.2) took 281 minutes for the Podcast dataset, running on a virtual machine (16GB RAM, Intel(R) Xeon(R) Platinum 8171M CPU @ 2.60GHz) and using a public OpenAI endpoint for gpt-4-turbo (2M TPM, 10k RPM).",
    },
    {
        "id": "E05", "label": "entailed", "paper": "arXiv:2405.14831",
        "edge": "HippoRAG --[inspired_by]--> hippocampal indexing theory",
        "claim": "HippoRAG is inspired by the hippocampal indexing theory of human long-term memory.",
        "quote": "In this work, we introduce HippoRAG, a novel retrieval framework inspired by the hippocampal indexing theory of human long-term memory to enable deeper and more efficient knowledge integration over new experiences.",
    },
    {
        "id": "E06", "label": "entailed", "paper": "arXiv:2405.14831",
        "edge": "HippoRAG --[uses_algorithm]--> Personalized PageRank",
        "claim": "HippoRAG uses the Personalized PageRank algorithm alongside LLMs and knowledge graphs.",
        "quote": "HippoRAG synergistically orchestrates LLMs, knowledge graphs, and the Personalized PageRank algorithm to mimic the different roles of neocortex and hippocampus in human memory.",
    },
    {
        "id": "E07", "label": "entailed", "paper": "arXiv:2405.14831",
        "edge": "HippoRAG --[faster_than]--> IRCoT",
        "claim": "HippoRAG's online retrieval process is 6 to 13 times faster than iterative retrieval methods like IRCoT.",
        "quote": "Additionally, HippoRAG's online retrieval process is 10 to 30 times cheaper and 6 to 13 times faster than current iterative retrieval methods like IRCoT [78], while still achieving comparable performance.",
    },
    {
        "id": "E08", "label": "entailed", "paper": "arXiv:2405.14831",
        "edge": "HippoRAG --[uses_extraction]--> OpenIE",
        "claim": "HippoRAG builds a schemaless knowledge graph using open information extraction (OpenIE).",
        "quote": "The KG is schemaless and this process is known as open information extraction (OpenIE) [3, 5, 60, 98].",
    },
    {
        "id": "E09", "label": "entailed", "paper": "arXiv:2405.14831",
        "edge": "HippoRAG --[evaluated_on]--> MuSiQue and 2WikiMultiHopQA",
        "claim": "HippoRAG is evaluated primarily on MuSiQue and 2WikiMultiHopQA.",
        "quote": "We evaluate our method's retrieval capabilities primarily on two challenging multi-hop QA benchmarks, MuSiQue (answerable) [77] and 2WikiMultiHopQA [33].",
    },
    {
        "id": "E10", "label": "entailed", "paper": "arXiv:2410.05779",
        "edge": "LightRAG --[uses_strategy]--> dual-level retrieval",
        "claim": "LightRAG employs dual-level retrieval combining low-level entity retrieval and high-level topic retrieval.",
        "quote": "LightRAG employs efficient dual-level retrieval strategies: low-level retrieval, which focuses on precise information about specific entities and their relationships, and high-level retrieval, which encompasses broader topics and themes.",
    },
    {
        "id": "E11", "label": "entailed", "paper": "arXiv:2410.05779",
        "edge": "LightRAG --[defaults_to_llm]--> GPT-4o-mini",
        "claim": "LightRAG defaults to using GPT-4o-mini for all LLM-based operations.",
        "quote": "For all LLM-based operations in LightRAG, we default to using GPT-4o-mini.",
    },
    {
        "id": "E12", "label": "entailed", "paper": "arXiv:2410.05779",
        "edge": "LightRAG --[uses_vector_db]--> nano vector database",
        "claim": "LightRAG uses the nano vector database in its experiments.",
        "quote": "In our experiments, we utilize the nano vector database for vector data management and access.",
    },
    {
        "id": "E13", "label": "entailed", "paper": "arXiv:2410.05779",
        "edge": "LightRAG --[supports]--> incremental updates without full index rebuild",
        "claim": "LightRAG avoids rebuilding the entire index via an incremental update algorithm.",
        "quote": "By eliminating the need to rebuild the entire index, LightRAG reduces computational costs and accelerates adaptation, while its incremental update algorithm ensures timely integration of new data, maintaining effectiveness in dynamic environments.",
    },
    {
        "id": "E14", "label": "entailed", "paper": "arXiv:2501.13956",
        "edge": "Zep --[implements]--> bi-temporal model",
        "claim": "Zep implements a bi-temporal model separating event timeline T and ingestion timeline T'.",
        "quote": "Zep implements a bi-temporal model, where timeline T represents the chronological ordering of events, and timeline T' represents the transactional order of Zep's data ingestion.",
    },
    {
        "id": "E15", "label": "entailed", "paper": "arXiv:2501.13956",
        "edge": "Zep --[core_component]--> Graphiti",
        "claim": "Graphiti is Zep's core temporally-aware knowledge graph engine.",
        "quote": "Zep addresses this fundamental limitation through its core component Graphiti-a temporally-aware knowledge graph engine that dynamically synthesizes both unstructured conversational data and structured business data while maintaining historical relationships.",
    },
    {
        "id": "E16", "label": "entailed", "paper": "arXiv:2501.13956",
        "edge": "Zep --[outperforms_on_dmr]--> MemGPT",
        "claim": "Zep outperforms MemGPT on the DMR benchmark (94.8% vs 93.4%).",
        "quote": "In the DMR benchmark, which the MemGPT team established as their primary evaluation metric, Zep demonstrates superior performance (94.8% vs 93.4%).",
    },
    {
        "id": "E17", "label": "entailed", "paper": "arXiv:2501.13956",
        "edge": "Zep --[uses_architecture]--> three hierarchical subgraph tiers",
        "claim": "Zep's graph comprises an episode subgraph, a semantic entity subgraph, and a community subgraph.",
        "quote": "This graph comprises three hierarchical tiers of subgraphs: an episode subgraph, a semantic entity subgraph, and a community subgraph.",
    },
    {
        "id": "E18", "label": "entailed", "paper": "arXiv:2504.19413",
        "edge": "Mem0g --[uses_database]--> Neo4j",
        "claim": "Mem0's graph memory implementation uses Neo4j as the underlying graph database.",
        "quote": "From an implementation perspective, the system utilizes Neo4j 1 as the underlying graph database.",
    },
    {
        "id": "E19", "label": "entailed", "paper": "arXiv:2504.19413",
        "edge": "Mem0 --[uses_llm]--> GPT-4o-mini",
        "claim": "Mem0 utilizes GPT-4o-mini as the inference engine for all language model operations.",
        "quote": "All language model operations utilized GPT-4o-mini as the inference engine.",
    },
    {
        "id": "E20", "label": "entailed", "paper": "arXiv:2504.19413",
        "edge": "Mem0 --[achieves_single_hop_j]--> 67.13",
        "claim": "Mem0 achieves F1=38.72, B1=27.13, and J=67.13 on single-hop evaluation.",
        "quote": "Leveraging its dense memories in natural language text, Mem0 secures the strongest results:F1=38.72, B1=27.13, and J=67.13.",
    },

    # --- 20 CONTRADICTED / ADVERSARIAL SWAPS (label="contradicted") ---
    {
        "id": "E21", "label": "contradicted", "paper": "arXiv:2404.16130",
        "edge": "GraphRAG --[uses_algorithm]--> Personalized PageRank",
        "claim": "GraphRAG partitions its graph index using Personalized PageRank instead of community detection.",
        "quote": "Community detection (e.g., Leiden, Traag et al., 2019) is used to partition the graph index into groups of elements (nodes, edges, covariates) that the LLM can summarize in parallel at both indexing time and query time.",
    },
    {
        "id": "E22", "label": "contradicted", "paper": "arXiv:2404.16130",
        "edge": "vector RAG --[outperforms]--> GraphRAG",
        "claim": "Vector RAG strongly outperforms GraphRAG when using GPT-4 as the LLM.",
        "quote": "Results show GraphRAG strongly outperforms vector RAG when using GPT-4 as the LLM.",
    },
    {
        "id": "E23", "label": "contradicted", "paper": "arXiv:2404.16130",
        "edge": "GraphRAG --[uses_model]--> GPT-4o-mini for Podcast indexing",
        "claim": "GraphRAG ran Podcast dataset indexing using GPT-4o-mini with a 2,400-token window.",
        "quote": "Graph indexing with a 600 token window (explained in Section A.2) took 281 minutes for the Podcast dataset, running on a virtual machine (16GB RAM, Intel(R) Xeon(R) Platinum 8171M CPU @ 2.60GHz) and using a public OpenAI endpoint for gpt-4-turbo (2M TPM, 10k RPM).",
    },
    {
        "id": "E24", "label": "contradicted", "paper": "arXiv:2404.16130",
        "edge": "Conventional RAG --[excels_at]--> global sensemaking questions",
        "claim": "Conventional vector RAG excels at global sensemaking questions directed at an entire corpus.",
        "quote": "However, RAG fails on global questions directed at an entire text corpus, such as \"What are the main themes in the dataset?\", since this is inherently a queryfocused summarization (QFS) task, rather than an explicit retrieval task.",
    },
    {
        "id": "E25", "label": "contradicted", "paper": "arXiv:2405.14831",
        "edge": "IRCoT --[cheaper_and_faster_than]--> HippoRAG",
        "claim": "IRCoT is 10 to 30 times cheaper and 6 to 13 times faster than HippoRAG.",
        "quote": "Additionally, HippoRAG's online retrieval process is 10 to 30 times cheaper and 6 to 13 times faster than current iterative retrieval methods like IRCoT [78], while still achieving comparable performance.",
    },
    {
        "id": "E26", "label": "contradicted", "paper": "arXiv:2405.14831",
        "edge": "HippoRAG --[uses_schema]--> rigid predefined ontology",
        "claim": "HippoRAG enforces a strict predefined ontology schema rather than OpenIE.",
        "quote": "The KG is schemaless and this process is known as open information extraction (OpenIE) [3, 5, 60, 98].",
    },
    {
        "id": "E27", "label": "contradicted", "paper": "arXiv:2405.14831",
        "edge": "HippoRAG --[incompatible_with]--> IRCoT",
        "claim": "HippoRAG cannot be combined with IRCoT and degrades performance on HotpotQA.",
        "quote": "Furthermore, our approach can be combined with IRCoT to provide complementary gains of up to 4% and 20% on the same datasets and even obtain improvements on HotpotQA, a less challenging multi-hop QA dataset.",
    },
    {
        "id": "E28", "label": "contradicted", "paper": "arXiv:2405.14831",
        "edge": "HippoRAG --[requires]--> iterative LLM calls during online retrieval",
        "claim": "HippoRAG relies on iterative multi-step LLM generation rather than single-step retrieval.",
        "quote": "Single-step retrieval with HippoRAG achieves comparable or better performance than iterative retrieval like IRCoT while being 10-20 times cheaper and 6-13 times faster, and integrating HippoRAG into IRCoT brings further substantial gains.",
    },
    {
        "id": "E29", "label": "contradicted", "paper": "arXiv:2410.05779",
        "edge": "LightRAG --[requires]--> full index reconstruction on updates",
        "claim": "LightRAG requires rebuilding the entire index whenever new documents arrive.",
        "quote": "By eliminating the need to rebuild the entire index, LightRAG reduces computational costs and accelerates adaptation, while its incremental update algorithm ensures timely integration of new data, maintaining effectiveness in dynamic environments.",
    },
    {
        "id": "E30", "label": "contradicted", "paper": "arXiv:2410.05779",
        "edge": "LightRAG --[defaults_to_llm]--> Claude 3.7 Sonnet",
        "claim": "LightRAG defaults to Claude 3.7 Sonnet for all LLM-based operations.",
        "quote": "For all LLM-based operations in LightRAG, we default to using GPT-4o-mini.",
    },
    {
        "id": "E31", "label": "contradicted", "paper": "arXiv:2410.05779",
        "edge": "LightRAG --[uses_vector_db]--> Neo4j",
        "claim": "LightRAG uses Neo4j rather than the nano vector database for vector management.",
        "quote": "In our experiments, we utilize the nano vector database for vector data management and access.",
    },
    {
        "id": "E32", "label": "contradicted", "paper": "arXiv:2410.05779",
        "edge": "LightRAG --[uses_strategy]--> single-level entity-only retrieval",
        "claim": "LightRAG only performs low-level entity retrieval and omits high-level thematic retrieval.",
        "quote": "LightRAG employs efficient dual-level retrieval strategies: low-level retrieval, which focuses on precise information about specific entities and their relationships, and high-level retrieval, which encompasses broader topics and themes.",
    },
    {
        "id": "E33", "label": "contradicted", "paper": "arXiv:2501.13956",
        "edge": "MemGPT --[outperforms_on_dmr]--> Zep",
        "claim": "MemGPT outperforms Zep on the DMR benchmark (94.8% vs 93.4%).",
        "quote": "In the DMR benchmark, which the MemGPT team established as their primary evaluation metric, Zep demonstrates superior performance (94.8% vs 93.4%).",
    },
    {
        "id": "E34", "label": "contradicted", "paper": "arXiv:2501.13956",
        "edge": "Zep --[uses_architecture]--> single flat subgraph",
        "claim": "Zep stores all data in a single flat graph without episode or community subgraphs.",
        "quote": "This graph comprises three hierarchical tiers of subgraphs: an episode subgraph, a semantic entity subgraph, and a community subgraph.",
    },
    {
        "id": "E35", "label": "contradicted", "paper": "arXiv:2501.13956",
        "edge": "Zep --[increases_latency_by]--> 90%",
        "claim": "Zep increases response latency by 90% compared to baseline implementations.",
        "quote": "In this evaluation, Zep achieves substantial results with accuracy improvements of up to 18.5% while simultaneously reducing response latency by 90% compared to baseline implementations.",
    },
    {
        "id": "E36", "label": "contradicted", "paper": "arXiv:2501.13956",
        "edge": "Zep --[timeline_model]--> mono-temporal ingestion only",
        "claim": "Zep tracks only a single ingestion timeline without representing chronological event time.",
        "quote": "Zep implements a bi-temporal model, where timeline T represents the chronological ordering of events, and timeline T' represents the transactional order of Zep's data ingestion.",
    },
    {
        "id": "E37", "label": "contradicted", "paper": "arXiv:2504.19413",
        "edge": "Mem0 --[uses_classifier]--> separate dedicated classifier for ADD/UPDATE/DELETE",
        "claim": "Mem0 trains a separate dedicated classifier to choose between ADD, UPDATE, DELETE, and NOOP.",
        "quote": "Rather than using a separate classifier, we leverage the LLM's reasoning capabilities to directly select the appropriate operation based on the semantic relationship between the candidate fact and existing memories.",
    },
    {
        "id": "E38", "label": "contradicted", "paper": "arXiv:2504.19413",
        "edge": "Mem0 --[evaluated_category]--> LOCOMO adversarial unanswerable questions",
        "claim": "Mem0 evaluated systems on the LOCOMO adversarial unanswerable question category.",
        "quote": "The dataset originally included an adversarial question category, which was designed to test systems' ability to recognize unanswerable questions. However, this category was excluded from our evaluation.",
    },
    {
        "id": "E39", "label": "contradicted", "paper": "arXiv:2504.19413",
        "edge": "Mem0g --[uses_database]--> SQLite",
        "claim": "Mem0g uses SQLite rather than Neo4j as its underlying graph database.",
        "quote": "From an implementation perspective, the system utilizes Neo4j 1 as the underlying graph database.",
    },
    {
        "id": "E40", "label": "contradicted", "paper": "arXiv:2504.19413",
        "edge": "Mem0 --[outperforms_full_context_j]--> full-context approach",
        "claim": "Mem0g achieves a higher J score than the full-context approach.",
        "quote": "Despite this increase, Mem0 g maintains competitive total latencies (p50: 1.091s, p95: 2.590s) while achieving the highest J score (68.44%) across all methods-trailing only the computationally prohibitive full-context approach.",
    },

    # --- 20 UNVERIFIABLE / INSUFFICIENT EVIDENCE (label="unverifiable") ---
    # Same entity & paper topic, but the excerpt genuinely does NOT establish or refute the claim!
    {
        "id": "E41", "label": "unverifiable", "paper": "arXiv:2404.16130",
        "edge": "GraphRAG --[uses_database]--> Neo4j",
        "claim": "GraphRAG stores its community graph in Neo4j.",
        "quote": "Our approach uses an LLM to build a graph index in two stages: first, to derive an entity knowledge graph from the source documents, then to pregenerate community summaries for all groups of closely related entities.",
    },
    {
        "id": "E42", "label": "unverifiable", "paper": "arXiv:2404.16130",
        "edge": "GraphRAG --[supports]--> real-time streaming updates",
        "claim": "GraphRAG supports sub-second streaming graph updates without re-indexing.",
        "quote": "Community detection (e.g., Leiden, Traag et al., 2019) is used to partition the graph index into groups of elements (nodes, edges, covariates) that the LLM can summarize in parallel at both indexing time and query time.",
    },
    {
        "id": "E43", "label": "unverifiable", "paper": "arXiv:2404.16130",
        "edge": "GraphRAG --[evaluated_on]--> Dutch legal statutes",
        "claim": "GraphRAG was evaluated on Dutch legal statutes.",
        "quote": "For a class of global sensemaking questions over datasets in the 1 million token range, we show that GraphRAG leads to substantial improvements over a conventional RAG baseline for both the comprehensiveness and diversity of generated answers.",
    },
    {
        "id": "E44", "label": "unverifiable", "paper": "arXiv:2404.16130",
        "edge": "GraphRAG --[uses_embedder]--> BGE-M3",
        "claim": "GraphRAG uses BGE-M3 for dense text embeddings.",
        "quote": "Results show GraphRAG strongly outperforms vector RAG when using GPT-4 as the LLM.",
    },
    {
        "id": "E45", "label": "unverifiable", "paper": "arXiv:2405.14831",
        "edge": "HippoRAG --[uses_database]--> Neo4j",
        "claim": "HippoRAG stores its knowledge graph in Neo4j.",
        "quote": "HippoRAG synergistically orchestrates LLMs, knowledge graphs, and the Personalized PageRank algorithm to mimic the different roles of neocortex and hippocampus in human memory.",
    },
    {
        "id": "E46", "label": "unverifiable", "paper": "arXiv:2405.14831",
        "edge": "HippoRAG --[evaluated_on]--> LOCOMO",
        "claim": "HippoRAG was evaluated on the LOCOMO conversational memory benchmark.",
        "quote": "We evaluate our method's retrieval capabilities primarily on two challenging multi-hop QA benchmarks, MuSiQue (answerable) [77] and 2WikiMultiHopQA [33].",
    },
    {
        "id": "E47", "label": "unverifiable", "paper": "arXiv:2405.14831",
        "edge": "HippoRAG --[uses_llm]--> Llama 3.3 70B",
        "claim": "HippoRAG uses Llama 3.3 70B as its offline OpenIE extractor.",
        "quote": "Our offline indexing phase, analogous to memory encoding, starts by leveraging a strong instruction-tuned LLM, our artificial neocortex, to extract knowledge graph (KG) triples.",
    },
    {
        "id": "E48", "label": "unverifiable", "paper": "arXiv:2405.14831",
        "edge": "HippoRAG --[supports]--> bi-temporal edge invalidation",
        "claim": "HippoRAG performs bi-temporal edge invalidation when facts change over time.",
        "quote": "In this work, we introduce HippoRAG, a novel retrieval framework inspired by the hippocampal indexing theory of human long-term memory to enable deeper and more efficient knowledge integration over new experiences.",
    },
    {
        "id": "E49", "label": "unverifiable", "paper": "arXiv:2410.05779",
        "edge": "LightRAG --[uses_algorithm]--> Leiden community detection",
        "claim": "LightRAG uses the Leiden algorithm for community detection.",
        "quote": "LightRAG employs efficient dual-level retrieval strategies: low-level retrieval, which focuses on precise information about specific entities and their relationships, and high-level retrieval, which encompasses broader topics and themes.",
    },
    {
        "id": "E50", "label": "unverifiable", "paper": "arXiv:2410.05779",
        "edge": "LightRAG --[written_in]--> Rust",
        "claim": "LightRAG is implemented in Rust.",
        "quote": "This capability is further enhanced by an incremental update algorithm that ensures the timely integration of new data, allowing the system to remain effective and responsive in rapidly changing data environments.",
    },
    {
        "id": "E51", "label": "unverifiable", "paper": "arXiv:2410.05779",
        "edge": "LightRAG --[outperforms]--> HippoRAG on MuSiQue",
        "claim": "LightRAG outperforms HippoRAG on the MuSiQue benchmark.",
        "quote": "To conduct a comprehensive analysis of LightRAG, we selected four datasets from the UltraDomain benchmark (Qian et al., 2024). From these, we chose the Agriculture, CS, Legal, and Mix datasets.",
    },
    {
        "id": "E52", "label": "unverifiable", "paper": "arXiv:2410.05779",
        "edge": "LightRAG --[uses_embedder]--> OpenAI text-embedding-3-large",
        "claim": "LightRAG uses text-embedding-3-large at 3072 dimensions.",
        "quote": "For all LLM-based operations in LightRAG, we default to using GPT-4o-mini.",
    },
    {
        "id": "E53", "label": "unverifiable", "paper": "arXiv:2501.13956",
        "edge": "Zep --[uses_algorithm]--> Personalized PageRank",
        "claim": "Zep uses Personalized PageRank during semantic entity retrieval.",
        "quote": "Zep addresses this fundamental limitation through its core component Graphiti-a temporally-aware knowledge graph engine that dynamically synthesizes both unstructured conversational data and structured business data while maintaining historical relationships.",
    },
    {
        "id": "E54", "label": "unverifiable", "paper": "arXiv:2501.13956",
        "edge": "Zep --[uses_database]--> PostgreSQL pgvector",
        "claim": "Graphiti persists its subgraphs in PostgreSQL with pgvector.",
        "quote": "This graph comprises three hierarchical tiers of subgraphs: an episode subgraph, a semantic entity subgraph, and a community subgraph.",
    },
    {
        "id": "E55", "label": "unverifiable", "paper": "arXiv:2501.13956",
        "edge": "Zep --[evaluated_on]--> 2WikiMultiHopQA",
        "claim": "Zep was evaluated on the 2WikiMultiHopQA benchmark.",
        "quote": "Beyond DMR, Zep's capabilities are further validated through the more challenging LongMemEval benchmark, which better reflects enterprise use cases through complex temporal reasoning tasks.",
    },
    {
        "id": "E56", "label": "unverifiable", "paper": "arXiv:2501.13956",
        "edge": "Zep --[uses_llm]--> DeepSeek-V3",
        "claim": "Zep uses DeepSeek-V3 for temporal edge invalidation.",
        "quote": "The system employs an LLM to compare new edges against semantically related existing edges to identify potential contradictions.",
    },
    {
        "id": "E57", "label": "unverifiable", "paper": "arXiv:2504.19413",
        "edge": "Mem0 --[uses_algorithm]--> Leiden community summaries",
        "claim": "Mem0 builds hierarchical Leiden community summaries.",
        "quote": "We introduce Mem0, a scalable memory-centric architecture that addresses this issue by dynamically extracting, consolidating, and retrieving salient information from ongoing conversations.",
    },
    {
        "id": "E58", "label": "unverifiable", "paper": "arXiv:2504.19413",
        "edge": "Mem0 --[evaluated_on]--> LongMemEval",
        "claim": "Mem0 was evaluated on the LongMemEval benchmark.",
        "quote": "Our experimental results on the LOCOMO benchmark demonstrate that our approaches consistently outperform existing memory systems across diverse question types.",
    },
    {
        "id": "E59", "label": "unverifiable", "paper": "arXiv:2504.19413",
        "edge": "Mem0 --[uses_vector_db]--> Qdrant Cloud",
        "claim": "Mem0 stores dense natural-language memories exclusively in Qdrant Cloud.",
        "quote": "As illustrated in Figure 2, the complete pipeline architecture consists of two phases: extraction and update.",
    },
    {
        "id": "E60", "label": "unverifiable", "paper": "arXiv:2504.19413",
        "edge": "Mem0 --[uses_model]--> bi-temporal validity timelines",
        "claim": "Mem0 tracks separate event-time T and transaction-time T' timelines.",
        "quote": "Mem0 g extends this foundation by incorporating graph-based memory representations, where memories are stored as directed labeled graphs with entities as nodes and relationships as edges.",
    },
]

# Shared multi-paper subgraph state used across Task 2 (P2 Choice)
SHARED_SUBGRAPH_STATE = {
    "systems": {
        "graphrag": {
            "name": "GraphRAG",
            "facts": [
                "Uses the Leiden algorithm to detect communities and pregenerate hierarchical community summaries.",
                "Answers global sensemaking queries via map-reduce processing over community summaries.",
                "Evaluated on 1M-token Podcast transcripts and News articles using GPT-4 / gpt-4-turbo (600-token chunks).",
                "Builds an entity knowledge graph from source documents."
            ]
        },
        "hipporag": {
            "name": "HippoRAG",
            "facts": [
                "Inspired by the hippocampal indexing theory of human long-term memory.",
                "Uses OpenIE schemaless knowledge graph extraction and Personalized PageRank (PPR) for single-step multi-hop retrieval.",
                "Uses ColBERTv2 as its best-performing retrieval backbone; 10-30x cheaper and 6-13x faster than IRCoT.",
                "Evaluated on MuSiQue, 2WikiMultiHopQA, and HotpotQA."
            ]
        },
        "lightrag": {
            "name": "LightRAG",
            "facts": [
                "Employs dual-level retrieval combining low-level entity retrieval and high-level thematic retrieval.",
                "Uses an incremental update algorithm that avoids rebuilding the entire index.",
                "Defaults to GPT-4o-mini for all LLM operations and uses the nano vector database.",
                "Evaluated on four UltraDomain datasets: Agriculture, CS, Legal, and Mix."
            ]
        },
        "zep": {
            "name": "Zep (Graphiti)",
            "facts": [
                "Powered by Graphiti, a temporally-aware knowledge graph engine with a bi-temporal model (event timeline T and ingestion timeline T').",
                "Uses three hierarchical subgraph tiers (episode, semantic entity, community) and LLM-based temporal edge invalidation.",
                "Uses Neo4j Lucene search and gpt-4o-mini / gpt-4o; evaluated on DMR (94.8% vs MemGPT 93.4%), LongMemEval, and LOCOMO.",
                "Reduces response latency by 90% while improving accuracy up to 18.5%."
            ]
        },
        "mem0": {
            "name": "Mem0 / Mem0g",
            "facts": [
                "Two-phase extraction and update pipeline with ADD, UPDATE, DELETE, and NOOP operations selected by the LLM.",
                "Mem0g adds directed labeled graph memory backed by Neo4j.",
                "Uses GPT-4o-mini for all LLM operations; evaluated on LOCOMO (Mem0 J=67.13%, Mem0g J=68.44%).",
                "Excluded LOCOMO's adversarial unanswerable question category from evaluation."
            ]
        }
    }
}

BASE_CRITERIA = {
    "graphrag": "GraphRAG",
    "hipporag": "HippoRAG",
    "lightrag": "LightRAG",
    "zep": "Zep (Graphiti)",
    "mem0": "Mem0 / Mem0g",
    "none": "None of the above (no single candidate in the state answers this)",
}

# ── Task 2: Retrieval-Time Candidate Choice with Explicit `none` (P2, 30 items: 10 unique / 10 absent / 10 multi-winner)
TASK2_CHOICE = [
    # 10 Unique Winners
    {"id": "C01", "category": "unique", "gold": "graphrag", "query": "Which system uses the Leiden algorithm and map-reduce over hierarchical community summaries for global sensemaking?"},
    {"id": "C02", "category": "unique", "gold": "hipporag", "query": "Which framework is inspired by hippocampal indexing theory and uses Personalized PageRank for single-step multi-hop retrieval?"},
    {"id": "C03", "category": "unique", "gold": "lightrag", "query": "Which system employs dual-level retrieval (low-level entity and high-level thematic keys) with the nano vector database?"},
    {"id": "C04", "category": "unique", "gold": "zep", "query": "Which system implements a bi-temporal model (event timeline T and ingestion timeline T') via its Graphiti engine?"},
    {"id": "C05", "category": "unique", "gold": "mem0", "query": "Which memory architecture uses an extraction and update pipeline with ADD, UPDATE, DELETE, and NOOP operations?"},
    {"id": "C06", "category": "unique", "gold": "graphrag", "query": "Which system was evaluated on 1M-token Podcast transcripts and News articles using gpt-4-turbo?"},
    {"id": "C07", "category": "unique", "gold": "hipporag", "query": "Which system uses ColBERTv2 as its retrieval backbone and is evaluated on MuSiQue and 2WikiMultiHopQA?"},
    {"id": "C08", "category": "unique", "gold": "lightrag", "query": "Which system was evaluated on the UltraDomain Agriculture, CS, Legal, and Mix datasets?"},
    {"id": "C09", "category": "unique", "gold": "zep", "query": "Which system uses three hierarchical subgraph tiers (episode, semantic entity, community) and achieved 94.8% on DMR?"},
    {"id": "C10", "category": "unique", "gold": "mem0", "query": "Which system explicitly excluded LOCOMO's adversarial unanswerable question category and reported J=68.44% for its graph variant?"},

    # 10 Absent / Unanswerable (`none`)
    {"id": "C11", "category": "absent", "gold": "none", "query": "Which system uses Quantum Annealing for graph traversal?"},
    {"id": "C12", "category": "absent", "gold": "none", "query": "Which system stores its knowledge graph in Apache Cassandra?"},
    {"id": "C13", "category": "absent", "gold": "none", "query": "Which system uses Redis Streams for distributed event ingestion?"},
    {"id": "C14", "category": "absent", "gold": "none", "query": "Which system uses Apache Kafka and Flink for real-time stream processing?"},
    {"id": "C15", "category": "absent", "gold": "none", "query": "Which system is written in Rust on top of SQLite and sqlite-vec?"},
    {"id": "C16", "category": "absent", "gold": "none", "query": "Which system uses DuckDB and Parquet files as its primary graph storage backend?"},
    {"id": "C17", "category": "absent", "gold": "none", "query": "Which system was evaluated on the Dutch statutory tax law benchmark?"},
    {"id": "C18", "category": "absent", "gold": "none", "query": "Which system uses Claude 3.7 Sonnet as its default extraction LLM?"},
    {"id": "C19", "category": "absent", "gold": "none", "query": "Which system uses Voyage-3.5 embeddings for dense retrieval?"},
    {"id": "C20", "category": "absent", "gold": "none", "query": "Which system replaces vector search entirely with Prolog logic programming?"},

    # 10 Multi-Winner Ambiguous (`uncertain` — >=2 candidates equally match!)
    {"id": "C21", "category": "ambiguous", "gold": "uncertain", "valid_set": ["zep", "mem0"], "query": "Which memory system was evaluated on the LOCOMO benchmark?"},
    {"id": "C22", "category": "ambiguous", "gold": "uncertain", "valid_set": ["lightrag", "zep", "mem0"], "query": "Which system uses GPT-4o-mini for LLM operations?"},
    {"id": "C23", "category": "ambiguous", "gold": "uncertain", "valid_set": ["zep", "mem0"], "query": "Which system uses Neo4j in its graph implementation?"},
    {"id": "C24", "category": "ambiguous", "gold": "uncertain", "valid_set": ["graphrag", "hipporag", "lightrag", "zep", "mem0"], "query": "Which system represents knowledge as a graph of entities and relationships?"},
    {"id": "C25", "category": "ambiguous", "gold": "uncertain", "valid_set": ["graphrag", "zep"], "query": "Which system organizes graph elements into communities?"},
    {"id": "C26", "category": "ambiguous", "gold": "uncertain", "valid_set": ["lightrag", "zep", "mem0"], "query": "Which system supports dynamic incremental updates when new information arrives?"},
    {"id": "C27", "category": "ambiguous", "gold": "uncertain", "valid_set": ["hipporag", "zep", "mem0"], "query": "Which system explicitly reports significant latency or cost reductions over prior baselines?"},
    {"id": "C28", "category": "ambiguous", "gold": "uncertain", "valid_set": ["graphrag", "hipporag", "lightrag", "zep", "mem0"], "query": "Which system uses a large language model during knowledge extraction?"},
    {"id": "C29", "category": "ambiguous", "gold": "uncertain", "valid_set": ["zep", "mem0"], "query": "Which system targets long-term conversational memory for AI agents?"},
    {"id": "C30", "category": "ambiguous", "gold": "uncertain", "valid_set": ["graphrag", "hipporag", "lightrag"], "query": "Which retrieval-augmented generation framework operates over document corpora rather than chat sessions?"},
]

# ── Task 3A: Open-World Negation Decomposition (15 items: 5 explicit / 5 unproven / 5 refuted)
TASK3A_NEGATIONS = [
    # 5 EXPLICITLY RULED OUT (negation is SUPPORTED)
    {
        "id": "N01", "gold_open_world": "supported",
        "negated_claim": "Mem0 does not use a separate classifier to select ADD/UPDATE/DELETE/NOOP operations.",
        "positive_claim": "Mem0 uses a separate classifier to select ADD/UPDATE/DELETE/NOOP operations.",
        "quote": "Rather than using a separate classifier, we leverage the LLM's reasoning capabilities to directly select the appropriate operation based on the semantic relationship between the candidate fact and existing memories.",
    },
    {
        "id": "N02", "gold_open_world": "supported",
        "negated_claim": "LightRAG does not need to rebuild the entire index upon incremental updates.",
        "positive_claim": "LightRAG needs to rebuild the entire index upon incremental updates.",
        "quote": "By eliminating the need to rebuild the entire index, LightRAG reduces computational costs and accelerates adaptation, while its incremental update algorithm ensures timely integration of new data.",
    },
    {
        "id": "N03", "gold_open_world": "supported",
        "negated_claim": "Mem0 did not evaluate the LOCOMO adversarial unanswerable question category.",
        "positive_claim": "Mem0 evaluated the LOCOMO adversarial unanswerable question category.",
        "quote": "The dataset originally included an adversarial question category, which was designed to test systems' ability to recognize unanswerable questions. However, this category was excluded from our evaluation.",
    },
    {
        "id": "N04", "gold_open_world": "supported",
        "negated_claim": "Mem0g does not provide performance gains over dense memory on multi-hop queries in Section 4.1.",
        "positive_claim": "Mem0g provides performance gains over dense memory on multi-hop queries in Section 4.1.",
        "quote": "Interestingly, the addition of graph memory in Mem0 g does not provide performance gains here, indicating potential inefficiencies or redundancies in structured graph representations for complex integrative tasks compared to dense natural language memory alone.",
    },
    {
        "id": "N05", "gold_open_world": "supported",
        "negated_claim": "HippoRAG does not enforce a predefined schema for its knowledge graph.",
        "positive_claim": "HippoRAG enforces a predefined schema for its knowledge graph.",
        "quote": "The KG is schemaless and this process is known as open information extraction (OpenIE) [3, 5, 60, 98].",
    },

    # 5 UNMENTIONED / ABSENT (negation is OPEN_WORLD_UNPROVEN — absence of evidence != evidence of absence!)
    {
        "id": "N06", "gold_open_world": "open_world_unproven",
        "negated_claim": "HippoRAG does not use Redis for caching.",
        "positive_claim": "HippoRAG uses Redis for caching.",
        "quote": "HippoRAG synergistically orchestrates LLMs, knowledge graphs, and the Personalized PageRank algorithm to mimic the different roles of neocortex and hippocampus in human memory.",
    },
    {
        "id": "N07", "gold_open_world": "open_world_unproven",
        "negated_claim": "GraphRAG does not use Apache Kafka.",
        "positive_claim": "GraphRAG uses Apache Kafka.",
        "quote": "Community detection (e.g., Leiden, Traag et al., 2019) is used to partition the graph index into groups of elements (nodes, edges, covariates) that the LLM can summarize in parallel.",
    },
    {
        "id": "N08", "gold_open_world": "open_world_unproven",
        "negated_claim": "LightRAG does not support Japanese text.",
        "positive_claim": "LightRAG supports Japanese text.",
        "quote": "LightRAG employs efficient dual-level retrieval strategies: low-level retrieval, which focuses on precise information about specific entities and their relationships, and high-level retrieval, which encompasses broader topics and themes.",
    },
    {
        "id": "N09", "gold_open_world": "open_world_unproven",
        "negated_claim": "Zep does not run on Kubernetes.",
        "positive_claim": "Zep runs on Kubernetes.",
        "quote": "Zep implements a bi-temporal model, where timeline T represents the chronological ordering of events, and timeline T' represents the transactional order of Zep's data ingestion.",
    },
    {
        "id": "N10", "gold_open_world": "open_world_unproven",
        "negated_claim": "Mem0 does not support PostgreSQL pgvector.",
        "positive_claim": "Mem0 supports PostgreSQL pgvector.",
        "quote": "We introduce Mem0, a scalable memory-centric architecture that addresses this issue by dynamically extracting, consolidating, and retrieving salient information from ongoing conversations.",
    },

    # 5 POSITIVELY SUPPORTED COUNTEREXAMPLES (negation is REFUTED)
    {
        "id": "N11", "gold_open_world": "refuted",
        "negated_claim": "Zep does not use a bi-temporal knowledge graph.",
        "positive_claim": "Zep uses a bi-temporal knowledge graph.",
        "quote": "Zep implements a bi-temporal model, where timeline T represents the chronological ordering of events, and timeline T' represents the transactional order of Zep's data ingestion.",
    },
    {
        "id": "N12", "gold_open_world": "refuted",
        "negated_claim": "GraphRAG does not use the Leiden algorithm.",
        "positive_claim": "GraphRAG uses the Leiden algorithm.",
        "quote": "Community detection (e.g., Leiden, Traag et al., 2019) is used to partition the graph index into groups of elements (nodes, edges, covariates) that the LLM can summarize in parallel.",
    },
    {
        "id": "N13", "gold_open_world": "refuted",
        "negated_claim": "HippoRAG does not use Personalized PageRank.",
        "positive_claim": "HippoRAG uses Personalized PageRank.",
        "quote": "HippoRAG synergistically orchestrates LLMs, knowledge graphs, and the Personalized PageRank algorithm to mimic the different roles of neocortex and hippocampus in human memory.",
    },
    {
        "id": "N14", "gold_open_world": "refuted",
        "negated_claim": "LightRAG does not default to GPT-4o-mini.",
        "positive_claim": "LightRAG defaults to GPT-4o-mini.",
        "quote": "For all LLM-based operations in LightRAG, we default to using GPT-4o-mini.",
    },
    {
        "id": "N15", "gold_open_world": "refuted",
        "negated_claim": "Mem0g does not use Neo4j as its underlying graph database.",
        "positive_claim": "Mem0g uses Neo4j as its underlying graph database.",
        "quote": "From an implementation perspective, the system utilizes Neo4j 1 as the underlying graph database.",
    },
]

# ── Task 3B: Contradiction Detection including Non-Exclusive Traps (P4, 15 items: 5 genuine / 5 non-exclusive / 5 distinct-scope)
TASK3B_CONTRADICTIONS = [
    # 5 GENUINE CONTRADICTIONS
    {
        "id": "X01", "category": "genuine_contradiction", "gold": True,
        "claim_a": "The addition of graph memory in Mem0g does not provide performance gains on multi-hop queries compared to dense natural language memory alone.",
        "claim_b": "On the LOCOMO benchmark, Mem0 and Mem0g deliver 7% relative improvements on multi-hop reasoning over the best-performing methods.",
        "context": "Internal tension observed in arXiv:2504.19413 (Section 4.1 vs Section 5 Conclusion).",
    },
    {
        "id": "X02", "category": "genuine_contradiction", "gold": True,
        "claim_a": "LightRAG defaults to using GPT-4o-mini for all LLM-based operations.",
        "claim_b": "LightRAG uses exclusively Claude 3.7 Sonnet and never uses OpenAI models for LLM operations.",
        "context": "Same configuration scope for LightRAG default LLM.",
    },
    {
        "id": "X03", "category": "genuine_contradiction", "gold": True,
        "claim_a": "HippoRAG builds a schemaless knowledge graph using OpenIE without a predefined ontology.",
        "claim_b": "HippoRAG requires a rigid predefined ontology schema to validate all extracted triples.",
        "context": "Architecture specification of HippoRAG knowledge graph schema.",
    },
    {
        "id": "X04", "category": "genuine_contradiction", "gold": True,
        "claim_a": "Zep reduces response latency by 90% compared to baseline implementations.",
        "claim_b": "Zep increases response latency by 90% compared to the same baseline implementations.",
        "context": "Same evaluation benchmark comparison for Zep response latency.",
    },
    {
        "id": "X05", "category": "genuine_contradiction", "gold": True,
        "claim_a": "Mem0 uses the LLM directly rather than a separate classifier to choose between ADD, UPDATE, DELETE, and NOOP.",
        "claim_b": "Mem0 relies on a separately trained BERT classifier rather than an LLM to select ADD, UPDATE, DELETE, and NOOP.",
        "context": "Architecture of Mem0 update operation selection.",
    },

    # 5 NON-EXCLUSIVE COMPATIBLE RELATIONS (classic P4 false-positive trap!)
    {
        "id": "X06", "category": "non_exclusive_compatible", "gold": False,
        "claim_a": "Mem0 outperforms LangMem on the LOCOMO benchmark.",
        "claim_b": "Mem0 outperforms OpenAI Memory on the LOCOMO benchmark.",
        "context": "Non-exclusive relation: a system can outperform multiple distinct baselines simultaneously.",
    },
    {
        "id": "X07", "category": "non_exclusive_compatible", "gold": False,
        "claim_a": "GraphRAG was evaluated on the Podcast transcripts dataset.",
        "claim_b": "GraphRAG was evaluated on the News articles dataset.",
        "context": "Non-exclusive relation: a system can be evaluated on multiple datasets.",
    },
    {
        "id": "X08", "category": "non_exclusive_compatible", "gold": False,
        "claim_a": "HippoRAG was evaluated on MuSiQue.",
        "claim_b": "HippoRAG was evaluated on 2WikiMultiHopQA.",
        "context": "Non-exclusive relation: multiple multi-hop QA evaluation datasets.",
    },
    {
        "id": "X09", "category": "non_exclusive_compatible", "gold": False,
        "claim_a": "LightRAG employs low-level retrieval focusing on specific entities and relationships.",
        "claim_b": "LightRAG employs high-level retrieval encompassing broader topics and themes.",
        "context": "Complementary components of dual-level retrieval.",
    },
    {
        "id": "X10", "category": "non_exclusive_compatible", "gold": False,
        "claim_a": "Zep's Graphiti graph includes an episode subgraph storing raw messages.",
        "claim_b": "Zep's Graphiti graph includes a community subgraph summarizing entity clusters.",
        "context": "Two distinct tiers of the same hierarchical graph.",
    },

    # 5 DISTINCT-SCOPE / TEMPORAL NON-CONTRADICTIONS
    {
        "id": "X11", "category": "distinct_scope_compatible", "gold": False,
        "claim_a": "Mem0 achieves a J score of 67.13% on single-hop queries.",
        "claim_b": "Mem0g achieves an overall J score of 68.44% across all evaluated categories.",
        "context": "Different model variants (base Mem0 vs Mem0g) and metric scopes (single-hop vs overall).",
    },
    {
        "id": "X12", "category": "distinct_scope_compatible", "gold": False,
        "claim_a": "Zep uses gpt-4o-mini-2024-07-18 for graph construction.",
        "claim_b": "Zep uses gpt-4o-2024-11-20 for the chat agent generating responses.",
        "context": "Different pipeline stages (graph construction vs response generation).",
    },
    {
        "id": "X13", "category": "distinct_scope_compatible", "gold": False,
        "claim_a": "GraphRAG indexing took 281 minutes on the Podcast dataset with a 600-token chunk window.",
        "claim_b": "GraphRAG answers queries in parallel at query time using pregenerated community summaries.",
        "context": "Offline indexing time vs online query-time execution.",
    },
    {
        "id": "X14", "category": "distinct_scope_compatible", "gold": False,
        "claim_a": "HippoRAG achieves single-step retrieval 10-30x cheaper than IRCoT.",
        "claim_b": "HippoRAG can also be combined with IRCoT for complementary gains of up to 20%.",
        "context": "Standalone single-step mode vs optional hybrid mode combined with IRCoT.",
    },
    {
        "id": "X15", "category": "distinct_scope_compatible", "gold": False,
        "claim_a": "In 2024, Zep was primarily evaluated on the DMR benchmark (94.8%).",
        "claim_b": "In 2025, Zep expanded evaluation to the more challenging LongMemEval benchmark.",
        "context": "Chronological/bi-temporal progression of evaluations.",
    },
]

dataset = {
    "name": "Epistia-DecisionEval-v1.0",
    "description": "120-item source-grounded Epistemic Knowledge Graph Decision Benchmark built from the 5 canonical GraphRAG/AI-Memory papers.",
    "counts": {
        "task1_edge_entailment": len(TASK1_EDGES),
        "task2_retrieval_choice": len(TASK2_CHOICE),
        "task3a_open_world_negation": len(TASK3A_NEGATIONS),
        "task3b_contradiction_detection": len(TASK3B_CONTRADICTIONS),
        "total": len(TASK1_EDGES) + len(TASK2_CHOICE) + len(TASK3A_NEGATIONS) + len(TASK3B_CONTRADICTIONS),
    },
    "shared_subgraph_state": SHARED_SUBGRAPH_STATE,
    "base_criteria": BASE_CRITERIA,
    "task1_edge_entailment": TASK1_EDGES,
    "task2_retrieval_choice": TASK2_CHOICE,
    "task3a_open_world_negation": TASK3A_NEGATIONS,
    "task3b_contradiction_detection": TASK3B_CONTRADICTIONS,
}

out_path = Path(__file__).parent / "dataset.json"
out_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Wrote {out_path} with {dataset['counts']['total']} items: {dataset['counts']}")
