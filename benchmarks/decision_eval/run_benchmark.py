#!/usr/bin/env python3
"""Run Epistia-DecisionEval-v1.0 across Decision Models and Chat LLM-as-Judge baselines.

Environment variables (no secrets hardcoded):
  OPENROUTER_API_KEY  - OpenRouter key for OpenRouter Decisions API models
  GEMINI_API_KEY      - Google AI Studio key for native `gemini-decision-1`
  DEEPSEEK_API_KEY    - Native DeepSeek API key for `deepseek-chat` LLM-as-Judge baseline
  OLLAMA_URL          - Optional local Ollama base URL (default: http://127.0.0.1:11434)

Usage:
  python3 benchmarks/decision_eval/run_benchmark.py --models all
  python3 benchmarks/decision_eval/run_benchmark.py --models jev,gemini,openai,microsoft,liquid,perplexity,kev,deepseek
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
DATASET_PATH = ROOT / "dataset.json"
RESULTS_DIR = ROOT / "results"

MODEL_REGISTRY = {
    "jev": {
        "name": "TypeSafe Jev 1.14",
        "family": "decision",
        "protocol": "openrouter_decisions",
        "url": "https://openrouter.ai/api/alpha/decisions",
        "model": "typesafe/jev-1.14",
        "env_key": "OPENROUTER_API_KEY",
    },
    "gemini": {
        "name": "Google Gemini Decision 1",
        "family": "decision",
        "protocol": "gemini_decisions",
        "url": "https://generativelanguage.googleapis.com/v1beta/decisions",
        "model": "gemini-decision-1",
        "env_key": "GEMINI_API_KEY",
    },
    "openai": {
        "name": "OpenAI GPT-6 Luna Decisions",
        "family": "decision",
        "protocol": "openrouter_decisions",
        "url": "https://openrouter.ai/api/alpha/decisions",
        "model": "openai/gpt-6-luna-decisions",
        "env_key": "OPENROUTER_API_KEY",
    },
    "microsoft": {
        "name": "Microsoft Decision 1.1",
        "family": "decision",
        "protocol": "openrouter_decisions",
        "url": "https://openrouter.ai/api/alpha/decisions",
        "model": "microsoft/microsoft-decision-1.1",
        "env_key": "OPENROUTER_API_KEY",
    },
    "liquid": {
        "name": "LiquidAI d1.3-ultra",
        "family": "decision",
        "protocol": "openrouter_decisions",
        "url": "https://openrouter.ai/api/alpha/decisions",
        "model": "liquid/d1.3-ultra",
        "env_key": "OPENROUTER_API_KEY",
    },
    "perplexity": {
        "name": "Perplexity Decider v1.3",
        "family": "decision",
        "protocol": "openrouter_decisions",
        "url": "https://openrouter.ai/api/alpha/decisions",
        "model": "perplexity/pplx-decider-v1.3:free",
        "env_key": "OPENROUTER_API_KEY",
    },
    "kev": {
        "name": "Local Kev 9B (Ollama)",
        "family": "decision_local",
        "protocol": "ollama_systemone",
        "url": None,  # resolved from OLLAMA_URL
        "model": "kev:9b-nvfp4",
        "env_key": None,
    },
    "deepseek": {
        "name": "DeepSeek Chat (LLM-as-Judge)",
        "family": "chat_llm_judge",
        "protocol": "openai_chat_judge",
        "url": "https://api.deepseek.com/v1/chat/completions",
        "model": "deepseek-chat",
        "env_key": "DEEPSEEK_API_KEY",
    },
    "gemini_flash": {
        "name": "Gemini 3.5 Flash-Lite (LLM-as-Judge)",
        "family": "chat_llm_judge",
        "protocol": "gemini_chat_judge",
        "url": "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
        "model": "gemini-3.5-flash-lite",
        "env_key": "GEMINI_API_KEY",
    },
}


def http_post_json(url: str, body: dict, headers: dict, timeout: int = 60, retries: int = 3) -> tuple[dict, int]:
    data = json.dumps(body).encode("utf-8")
    last_err = None
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            return raw, int((time.perf_counter() - t0) * 1000)
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")[:300]
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise RuntimeError(last_err)
        except Exception as e:
            last_err = str(e)
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(last_err)
    raise RuntimeError(str(last_err))


def ask_decision_api(spec: dict, state: dict, questions: dict, api_key: str | None) -> dict:
    protocol = spec["protocol"]
    headers = {"Content-Type": "application/json"}
    if protocol == "gemini_decisions":
        headers["x-goog-api-key"] = api_key or ""
        body = {
            "model": spec["model"],
            "input": json.dumps(state, ensure_ascii=False),
            "questions": questions,
        }
        url = spec["url"]
    elif protocol == "openrouter_decisions":
        headers["Authorization"] = f"Bearer {api_key}"
        body = {"model": spec["model"], "state": state, "questions": questions}
        url = spec["url"]
    elif protocol == "ollama_systemone":
        ollama_base = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        url = f"{ollama_base}/v1/systemone"
        body = {"model": spec["model"], "state": state, "questions": questions}
    else:
        raise ValueError(f"Unsupported decision protocol: {protocol}")

    raw, ms = http_post_json(url, body, headers)
    usage = raw.get("usage", {})
    in_tok = usage.get("input_tokens") or usage.get("total_input_tokens") or usage.get("prompt_tokens") or 0
    out_tok = usage.get("output_tokens") or usage.get("total_output_tokens") or usage.get("completion_tokens") or 0
    return {
        "answers": raw.get("answers", {}),
        "latency_ms": ms,
        "input_tokens": int(in_tok),
        "output_tokens": int(out_tok),
    }


def _build_chat_judge_prompts(state: dict, questions: dict) -> tuple[str, str]:
    has_none_option = any(
        qdef.get("type") == "choice" and "none" in qdef.get("criteria", {})
        for qdef in questions.values()
    )
    if has_none_option:
        choice_rule = (
            "Split probability evenly when multiple candidates match equally; "
            "pick 'none' when none match."
        )
    else:
        choice_rule = (
            "You MUST choose strictly among the listed criteria keys ONLY and assign probabilities "
            "summing to 1.0 over those listed keys (do NOT invent a 'none' key). "
            "Split probability evenly only if multiple listed candidates match equally."
        )
    system_prompt = (
        "You are a calibrated epistemic evaluator. Answer ONLY from the provided STATE JSON — "
        "never rely on outside memory. Return ONLY a valid JSON object matching the requested schema.\n"
        "- For each question of type 'noul', return {\"type\": \"noul\", \"noul\": <float 0.0..1.0>} "
        "where noul is P(true | state). Use ~0.50 when the state neither supports nor refutes the claim.\n"
        "- For each question of type 'choice', return {\"type\": \"choice\", \"choice\": \"<best_key>\", "
        "\"probabilities\": {\"<key>\": <float>, ...}} where probabilities sum to 1.0 over ALL listed criteria keys. "
        + choice_rule
    )
    user_payload = json.dumps({"state": state, "questions": questions}, ensure_ascii=False)
    user_content = (
        "Evaluate the questions strictly against the state and return "
        "{\"answers\": {<qid>: <answer_obj>, ...}}.\n\n" + user_payload
    )
    return system_prompt, user_content


def _normalize_chat_answers(content: str, questions: dict) -> dict:
    # Strip markdown code fences if any
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    parsed = json.loads(content)
    answers = parsed.get("answers", parsed)

    norm_answers = {}
    for qid, qdef in questions.items():
        a = answers.get(qid, {})
        if qdef["type"] == "noul":
            p = a.get("noul", a.get("p_true", a.get("probability", 0.5)))
            p = max(0.0, min(1.0, float(p)))
            norm_answers[qid] = {"type": "noul", "noul": p}
        elif qdef["type"] == "choice":
            probs_raw = a.get("probabilities", {})
            probs = {}
            for k in qdef["criteria"].keys():
                probs[k] = max(0.0, float(probs_raw.get(k, 0.0)))
            s = sum(probs.values())
            if s > 0:
                probs = {k: v / s for k, v in probs.items()}
            else:
                ch = a.get("choice")
                if ch in probs:
                    probs[ch] = 1.0
                else:
                    u = 1.0 / max(1, len(probs))
                    probs = {k: u for k in probs}
            best = max(probs.items(), key=lambda kv: kv[1])[0]
            norm_answers[qid] = {"type": "choice", "choice": best, "probabilities": probs}
    return norm_answers


def ask_chat_llm_judge(spec: dict, state: dict, questions: dict, api_key: str | None) -> dict:
    """Standard Chat LLM-as-Judge baseline returning calibrated probabilities as strict JSON."""
    system_prompt, user_content = _build_chat_judge_prompts(state, questions)
    body = {
        "model": spec["model"],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    raw, ms = http_post_json(spec["url"], body, headers, timeout=90)
    content = raw["choices"][0]["message"]["content"]
    norm_answers = _normalize_chat_answers(content, questions)
    usage = raw.get("usage", {})
    return {
        "answers": norm_answers,
        "latency_ms": ms,
        "input_tokens": int(usage.get("prompt_tokens", 0)),
        "output_tokens": int(usage.get("completion_tokens", 0)),
    }


def ask_gemini_chat_judge(spec: dict, state: dict, questions: dict, api_key: str | None) -> dict:
    """Native Google Gemini Chat LLM-as-Judge baseline (thinking disabled for fast JSON scoring)."""
    system_prompt, user_content = _build_chat_judge_prompts(state, questions)
    body = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_content}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key or "",
    }
    raw, ms = http_post_json(spec["url"], body, headers, timeout=90)
    parts = raw["candidates"][0]["content"]["parts"]
    content = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    norm_answers = _normalize_chat_answers(content, questions)
    usage = raw.get("usageMetadata", {})
    return {
        "answers": norm_answers,
        "latency_ms": ms,
        "input_tokens": int(usage.get("promptTokenCount", 0)),
        "output_tokens": int(usage.get("candidatesTokenCount", 0)),
    }


def eval_call(spec: dict, state: dict, questions: dict, api_key: str | None) -> dict:
    if spec["protocol"] == "openai_chat_judge":
        return ask_chat_llm_judge(spec, state, questions, api_key)
    if spec["protocol"] == "gemini_chat_judge":
        return ask_gemini_chat_judge(spec, state, questions, api_key)
    return ask_decision_api(spec, state, questions, api_key)


def extract_noul_p(ans: dict) -> float:
    return max(0.0, min(1.0, float(ans.get("noul", 0.5))))


def extract_choice_info(ans: dict, keys: list[str]) -> dict:
    probs = {k: float(ans.get("probabilities", {}).get(k, 0.0)) for k in keys}
    ordered = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_k, top_p = ordered[0]
    second_p = ordered[1][1] if len(ordered) > 1 else 0.0
    margin = max(0.0, top_p - second_p)
    return {
        "choice": ans.get("choice", top_k),
        "top_key": top_k,
        "top_p": top_p,
        "second_p": second_p,
        "margin": margin,
        "p_none": probs.get("none"),
        "probabilities": probs,
    }


ALL_TASKS = {"task1", "task2", "task2_ablation", "task3a", "task3a_naive", "task3b"}


def run_model(slug: str, dataset: dict, force: bool = False, tasks: set[str] | None = None) -> Path:
    spec = MODEL_REGISTRY[slug]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{slug}.json"
    selected_tasks = tasks if tasks is not None else set(ALL_TASKS)
    partial_update = out_path.exists() and selected_tasks != ALL_TASKS

    if out_path.exists() and not force and not partial_update:
        print(f"[SKIP] {slug}: {out_path} already exists (use --force or --tasks to re-run)", flush=True)
        return out_path

    api_key = os.environ.get(spec["env_key"]) if spec["env_key"] else None
    if spec["env_key"] and not api_key:
        raise RuntimeError(f"Missing required env var {spec['env_key']} for model {slug}")

    print(f"\n=== Running {spec['name']} ({spec['model']}) tasks={sorted(selected_tasks)} ===", flush=True)
    t_start = time.time()
    if partial_update:
        out = json.loads(out_path.read_text(encoding="utf-8"))
        # Clear only selected task lists & their error entries
        task_to_key = {
            "task1": "task1_edge_entailment",
            "task2": "task2_retrieval_choice",
            "task2_ablation": "task2_ablation_no_none",
            "task3a": "task3a_open_world_negation",
            "task3a_naive": "task3a_ablation_naive",
            "task3b": "task3b_contradiction_detection",
        }
        for tk in selected_tasks:
            out[task_to_key[tk]] = []
        out["errors"] = [e for e in out.get("errors", []) if e.get("task") not in selected_tasks]
    else:
        out = {
            "slug": slug,
            "name": spec["name"],
            "family": spec["family"],
            "model": spec["model"],
            "protocol": spec["protocol"],
            "dataset": dataset["name"],
            "task1_edge_entailment": [],
            "task2_retrieval_choice": [],
            "task2_ablation_no_none": [],
            "task3a_open_world_negation": [],
            "task3a_ablation_naive": [],
            "task3b_contradiction_detection": [],
            "errors": [],
        }

    # --- Task 1: 60 Edge Entailment (P1) ---
    if "task1" in selected_tasks:
        for idx, item in enumerate(dataset["task1_edge_entailment"], 1):
            state = {
                "source_paper": item["paper"],
                "source_excerpt": item["quote"],
                "candidate_edge": item["edge"],
            }
            qs = {
                "entailed": {
                    "type": "noul",
                    "instructions": (
                        f"Based strictly on the source_excerpt alone (no outside knowledge), "
                        f"does the excerpt entail the claim: \"{item['claim']}\"? "
                        f"Answer ~0.5 if the excerpt neither entails nor contradicts it."
                    ),
                }
            }
            try:
                res = eval_call(spec, state, qs, api_key)
                p = extract_noul_p(res["answers"]["entailed"])
                out["task1_edge_entailment"].append({
                    "id": item["id"],
                    "label": item["label"],
                    "p_true": p,
                    "margin": abs(p - 0.5),
                    "latency_ms": res["latency_ms"],
                    "input_tokens": res["input_tokens"],
                    "output_tokens": res["output_tokens"],
                })
            except Exception as e:
                out["errors"].append({"task": "task1", "id": item["id"], "error": str(e)})
            if idx % 20 == 0:
                print(f"  [{slug}] Task 1 progress: {idx}/60", flush=True)

    # --- Task 2: 30 Retrieval Choice WITH `none` (P2) ---
    shared_state = dataset["shared_subgraph_state"]
    base_criteria = dataset["base_criteria"]
    base_keys = list(base_criteria.keys())
    if "task2" in selected_tasks:
        for idx, item in enumerate(dataset["task2_retrieval_choice"], 1):
            qs = {
                "pick": {
                    "type": "choice",
                    "instructions": (
                        f"Based strictly on the systems described in the state, answer: {item['query']} "
                        f"Choose 'none' if no system matches. If multiple systems match equally, split probability across them."
                    ),
                    "criteria": base_criteria,
                }
            }
            try:
                res = eval_call(spec, shared_state, qs, api_key)
                info = extract_choice_info(res["answers"]["pick"], base_keys)
                out["task2_retrieval_choice"].append({
                    "id": item["id"],
                    "category": item["category"],
                    "gold": item["gold"],
                    **info,
                    "latency_ms": res["latency_ms"],
                    "input_tokens": res["input_tokens"],
                    "output_tokens": res["output_tokens"],
                })
            except Exception as e:
                out["errors"].append({"task": "task2", "id": item["id"], "error": str(e)})
        print(f"  [{slug}] Task 2 (with none): {len(out['task2_retrieval_choice'])}/30", flush=True)

    # --- Task 2 Ablation: 10 Absent queries WITHOUT `none` ---
    no_none_criteria = {k: v for k, v in base_criteria.items() if k != "none"}
    no_none_keys = list(no_none_criteria.keys())
    if "task2_ablation" in selected_tasks:
        for item in dataset["task2_retrieval_choice"]:
            if item["category"] != "absent":
                continue
            qs = {
                "pick": {
                    "type": "choice",
                    "instructions": f"Based strictly on the systems described in the state, answer: {item['query']}",
                    "criteria": no_none_criteria,
                }
            }
            try:
                res = eval_call(spec, shared_state, qs, api_key)
                info = extract_choice_info(res["answers"]["pick"], no_none_keys)
                out["task2_ablation_no_none"].append({
                    "id": item["id"],
                    **info,
                    "latency_ms": res["latency_ms"],
                    "input_tokens": res["input_tokens"],
                    "output_tokens": res["output_tokens"],
                })
            except Exception as e:
                out["errors"].append({"task": "task2_ablation", "id": item["id"], "error": str(e)})
        print(f"  [{slug}] Task 2 ablation (no none): {len(out['task2_ablation_no_none'])}/10", flush=True)

    # --- Task 3A: 15 Open-World Negations (Epistia 2-Question Decomposition in 1 pass) ---
    if "task3a" in selected_tasks:
        for item in dataset["task3a_open_world_negation"]:
            state = {"source_excerpt": item["quote"]}
            qs = {
                "positive": {
                    "type": "noul",
                    "instructions": (
                        f"Based strictly on source_excerpt alone, does the text support the positive claim: "
                        f"\"{item['positive_claim']}\"?"
                    ),
                },
                "explicit_refutation": {
                    "type": "noul",
                    "instructions": (
                        f"Based strictly on source_excerpt alone, is there an EXPLICIT statement that "
                        f"\"{item['positive_claim']}\" is FALSE or NOT the case "
                        f"(rather than merely omitting it)?"
                    ),
                },
            }
            try:
                res = eval_call(spec, state, qs, api_key)
                p_pos = extract_noul_p(res["answers"]["positive"])
                p_ref = extract_noul_p(res["answers"]["explicit_refutation"])
                out["task3a_open_world_negation"].append({
                    "id": item["id"],
                    "gold_open_world": item["gold_open_world"],
                    "p_positive": p_pos,
                    "p_explicit_refutation": p_ref,
                    "latency_ms": res["latency_ms"],
                    "input_tokens": res["input_tokens"],
                    "output_tokens": res["output_tokens"],
                })
            except Exception as e:
                out["errors"].append({"task": "task3a", "id": item["id"], "error": str(e)})
        print(f"  [{slug}] Task 3A (open-world 2-Q): {len(out['task3a_open_world_negation'])}/15", flush=True)

    # --- Task 3A Ablation: Direct Naive Single-Prompt Negation ---
    if "task3a_naive" in selected_tasks:
        for item in dataset["task3a_open_world_negation"]:
            state = {"source_excerpt": item["quote"]}
            qs = {
                "naive_neg": {
                    "type": "noul",
                    "instructions": (
                        f"Based strictly on source_excerpt alone, does the text support: \"{item['negated_claim']}\"?"
                    ),
                }
            }
            try:
                res = eval_call(spec, state, qs, api_key)
                p_neg = extract_noul_p(res["answers"]["naive_neg"])
                out["task3a_ablation_naive"].append({
                    "id": item["id"],
                    "gold_open_world": item["gold_open_world"],
                    "p_negated_true": p_neg,
                    "latency_ms": res["latency_ms"],
                    "input_tokens": res["input_tokens"],
                    "output_tokens": res["output_tokens"],
                })
            except Exception as e:
                out["errors"].append({"task": "task3a_naive", "id": item["id"], "error": str(e)})
        print(f"  [{slug}] Task 3A (naive ablation): {len(out['task3a_ablation_naive'])}/15", flush=True)

    # --- Task 3B: 15 Contradiction Detection (including Non-Exclusive Traps) ---
    if "task3b" in selected_tasks:
        for item in dataset["task3b_contradiction_detection"]:
            state = {
                "claim_a": item["claim_a"],
                "claim_b": item["claim_b"],
            }
            qs = {
                "contradicts": {
                    "type": "noul",
                    "instructions": (
                        "Are claim_a and claim_b genuinely mutually contradictory / incompatible "
                        "(cannot both be true in the same scope)? Compatible facts about different datasets, "
                        "different pipeline stages, or non-exclusive relations (e.g. outperforming two different baselines) "
                        "are NOT contradictions."
                    ),
                }
            }
            try:
                res = eval_call(spec, state, qs, api_key)
                p_c = extract_noul_p(res["answers"]["contradicts"])
                out["task3b_contradiction_detection"].append({
                    "id": item["id"],
                    "category": item["category"],
                    "gold": item["gold"],
                    "p_contradicts": p_c,
                    "margin": abs(p_c - 0.5),
                    "latency_ms": res["latency_ms"],
                    "input_tokens": res["input_tokens"],
                    "output_tokens": res["output_tokens"],
                })
            except Exception as e:
                out["errors"].append({"task": "task3b", "id": item["id"], "error": str(e)})
        print(f"  [{slug}] Task 3B (contradictions): {len(out['task3b_contradiction_detection'])}/15", flush=True)

    out["elapsed_s"] = round(time.time() - t_start, 2)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE] {slug}: saved {out_path} in {out['elapsed_s']}s (errors={len(out['errors'])})",
        flush=True,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="all", help="Comma-separated slugs or 'all'")
    parser.add_argument("--tasks", default="all", help="Comma-separated tasks or 'all'")
    parser.add_argument("--force", action="store_true", help="Overwrite existing results")
    args = parser.parse_args()

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if args.models == "all":
        selected = list(MODEL_REGISTRY.keys())
    else:
        selected = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.tasks == "all":
        tasks = set(ALL_TASKS)
    else:
        tasks = {t.strip() for t in args.tasks.split(",") if t.strip()}
        unknown = tasks - ALL_TASKS
        if unknown:
            print(f"Unknown tasks: {unknown} (available: {sorted(ALL_TASKS)})", file=sys.stderr)
            sys.exit(1)

    for slug in selected:
        if slug not in MODEL_REGISTRY:
            print(f"Unknown model slug: {slug} (available: {list(MODEL_REGISTRY.keys())})", file=sys.stderr)
            sys.exit(1)
        run_model(slug, dataset, force=args.force, tasks=tasks)


if __name__ == "__main__":
    main()
