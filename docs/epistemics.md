# Epistemic Reasoning, Verification & Judges

Most AI assistants are tuned to always sound helpful and confident — even when their retrieval returned weak, outdated, or contradictory snippets. Epistia flips that default: **never fabricate certainty**.

---

## 1. Judgement Separated from Narration

Epistia splits answering a question into two strictly separate stages:

1. **Judgement (the `Judge` trait):**
   Evaluates structured questions against an exact JSON snapshot of retrieved graph facts and verbatim source passages:
   - **Binary entailment:** *"Does the evidence support claim X?"*
   - **Multiple choice with explicit `"none"`:** *"Which candidate answers the question — or is none of them supported?"*
   - **Graded scoring:** Confidence / relevance scoring across a discrete scale.
   Every judgement returns calibrated probabilities, a **margin**, an **Accepted / BelowMargin** gate result, and is archived in the `decision` table with a SHA-256 hash of its exact input state so any verdict can be audited and replayed later.

2. **Narration (`epistia-ask --narrate`, optional):**
   Translates the already-finalized verdict into natural-language prose in the user's language — without ever being allowed to override the judge's decision.

---

## 2. Supported Decision Models (Why Not Chat LLMs?)

Epistia intentionally uses **calibrated single-forward-pass decision models (`0` generated output tokens)** as its Judge rather than prompting a generative chat LLM to print JSON probabilities. Chat LLMs are far too slow for batched verification and produce uncalibrated text guesses rather than true probability distributions.

| Deployment | Model Example | Endpoint & Config | Best For |
|---|---|---|---|
| **Google Gemini Decisions API** | **`gemini-decision-1`** | `provider: gemini`, `base_url: https://generativelanguage.googleapis.com/v1beta/decisions` (`api_key: ${GEMINI_API_KEY}`) | **Fastest zero-GPU start** — free developer tier via Google AI Studio, ~200ms latency, 262k context |
| **Local / Open-Weights on Ollama** | **Kev** (open-weights HuggingFace model, e.g. `kev:9b-nvfp4`) | `provider: systemone`, `base_url: http://127.0.0.1:11434` (no API key required) | **100% local, private, zero-cost verification** on your own machine or homelab |
| **Hosted System One (OpenRouter)** | **System One's Jev** (e.g. `typesafe/jev-1.14`) | `provider: systemone`, `base_url: https://openrouter.ai/api/alpha/decisions` (`api_key: ${OPENROUTER_API_KEY}`) | Hosted high-calibration decision model alongside OpenRouter embeddings & LLMs |

*(Running completely without a Judge? Epistia still works cleanly offline as a full-text + vector + layered knowledge graph and SQL engine — you only need a decision model when you want automated entailment verification, contradiction checking, or calibrated reasoning.)*

---

## 3. Confidence Margins, Tentative Edges & Corroboration

- **Confidence Margin Gates:**
  - For **entailment** (`yes/no`), an edge is only promoted to `confirmed` if `|p - 0.5| ≥ margin` (default `margin = 0.20`, i.e. `p ≥ 0.70` to confirm, `p ≤ 0.30` to reject).
  - For **multiple choice**, the top candidate must beat the runner-up (including the explicit `"none"` option!) by at least `margin`. Otherwise Epistia returns `uncertain` and surfaces the top candidates with their probabilities.
- **Tentative Edges & Weak-Link Capping:**
  Edges that fall in the borderline band (`0.45 ≤ p < 0.5 + margin`) remain `proposed` (tentative). They can still participate with damped weight during traversal, and any answer relying on a tentative edge automatically caps its final certainty (`weak-link composition`).
- **Multi-Source Corroboration:**
  When multiple independent sources support the same relationship (even with synonymous verbs), Epistia stores each source's verification independently in `edge_evidence` and combines them via **damped log-odds** (`corroboration_alpha`, default `0.70`). Two or three moderate independent sources can promote an edge to `confirmed`, while repeated negative scores never artificially inflate confidence.
- **Contradiction Detection:**
  During verification, Epistia checks for both direct conflicts on the same `(subject, object)` pair *and* conflicting targets for the same `(subject, relation)` (e.g. a service moving from Host A to Host B). Conflicts are recorded explicitly in the `contradiction` table and surfaced for resolution rather than silently overwritten.

---

## 4. Open-World Query Semantics

Standard claim verifiers fail badly on negations (*"X does not use Y"*) and quantifiers (*"Every service uses TLS"*). `epistia-ask` prevents false certainties by decomposing questions into atomic positive claims and exact SQL checks:

| Verdict (`AskStatus`) | Plain-English Meaning |
|---|---|
| `confident` / `supported` | Verified evidence clearly supports the answer above the confidence margin. |
| `refuted` | Verified evidence actively contradicts the claim. |
| `counterexample_found` | At least one concrete counterexample exists in the graph. |
| `open_world_unproven` | Neither confirmed nor refuted in the graph — absence of evidence is **not** proof of absence. |
| `supported_within_known_graph` | Every matching entity *currently known in the graph* satisfies the condition (with an explicit open-world caveat). |
| `none_relevant` | No part of the corpus matches the question (used in corpus-wide summaries to prevent off-topic hallucination). |
| `uncertain` | Evidence is too weak or split too closely; inspect via `epistia_explain_uncertainty` or Studio's *"Why this score?"*. |
| `conflicting` | Active unresolved contradictions exist between verified sources. |
| `no_evidence` | No relevant entities or edges were found in the graph at all. |
