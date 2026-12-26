#!/usr/bin/env python3
"""Evaluate `memo-model-3b-global` on the 20 Global Aggregation questions (`GA-01..GA-20`).

Architecture (strictly zero arithmetic inside 3B weights!):
  1. Executive LLM asks `memo-model-3b-global` for the COMPLETE relevant directory
     (teams / projects / incidents / policies / architecture) — up to 2 catalog probes.
  2. Executive LLM (`gemini-3.5-flash-lite`) reads those exact lists and performs the
     COUNT / SUM / AVG / MIN / MAX / GROUP BY carefully step-by-step.

Usage (after loading `memo-model-3b-global` into local Ollama):
  $env:PRIMARY_MODEL="gemini-3.5-flash-lite"
  python -m evaluation.eval_memo_v3_global --memo-model memo-model-3b-global
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from evaluation.ablation_memo_mh import ask_ollama
from evaluation.metrics import judge_accuracy
from utils.llm_client import get_llm_client

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

BENCH_PATH = ROOT_DIR / "data" / "global_agg_benchmark.json"
PREV_PATH = ROOT_DIR / "evaluation" / "results" / "global_agg_results.json"
OUT_PATH = ROOT_DIR / "evaluation" / "results" / "global_agg_v3_results.json"

ROUTER_SYSTEM = """You answer corpus-wide HeliosGrid Systems questions by asking `memo-model-3b-global` for COMPLETE canonical directories.

Available directories inside `memo-model-3b-global`:
- "List ALL teams at HeliosGrid Systems with their office, lead, and headcount."
- "List ALL projects at HeliosGrid Systems with their owner team, status, and annual budget."
- "List ALL incidents at HeliosGrid Systems with their date, severity, duration, and owner team."
- "List ALL internal policies at HeliosGrid Systems with their owner team."
- "List ALL architecture components at HeliosGrid Systems with their owner team."

Pick 1 or 2 directory queries needed to answer the User Question (do NOT ask the 3B model to sum or count!).
Return ONLY valid JSON:
{"queries": ["exact directory query 1", "optional directory query 2"]}"""

CALC_SYSTEM = """You are the Executive LLM performing exact counting, summing, averaging, filtering, min/max, and sorting over the directory listings returned by `memo-model-3b-global`.

Show a brief itemized check (e.g., list each number you add) and then state the crisp final answer clearly.
Do NOT invent entries not present in the directory listings. If a listing is `UNKNOWN:` or incomplete, abstain cleanly."""


def _parse_queries(raw: str) -> list[str]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        obj = json.loads(m.group(0)) if m else {}
    qs = obj.get("queries") if isinstance(obj, dict) else None
    if isinstance(qs, list) and qs:
        return [str(q).strip() for q in qs[:2] if str(q).strip()]
    return ["List ALL projects at HeliosGrid Systems with their owner team, status, and annual budget."]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate memo-model-3b-global on GA-01..GA-20.")
    parser.add_argument("--memo-model", default="memo-model-3b-global")
    args = parser.parse_args()

    qs = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    client = get_llm_client()
    rows: list[dict[str, Any]] = []

    for i, q in enumerate(qs, start=1):
        route = client.generate(
            prompt=f"User Question: {q['question']}\n\nJSON only.",
            system_prompt=ROUTER_SYSTEM,
            temperature=0.0,
            max_tokens=180,
        )
        dir_queries = _parse_queries(route.text)
        mem_blocks: list[str] = []
        mem_ms = 0.0
        mem_toks = 0
        for dq in dir_queries:
            ans, ms, toks = ask_ollama(dq, model=args.memo_model, temperature=0.05)
            mem_ms += ms
            mem_toks += toks
            mem_blocks.append(f"Directory Query: {dq}\nReturned:\n{ans}")

        calc = client.generate(
            prompt=(
                f"User Question: {q['question']}\n\n"
                + "\n\n---\n\n".join(mem_blocks)
                + "\n\nCompute the exact answer carefully."
            ),
            system_prompt=CALC_SYSTEM,
            temperature=0.0,
            max_tokens=450,
        )
        j = judge_accuracy(
            client=client,
            question=q["question"],
            q_type="multi_hop",
            reference_answer=q["expected_answer"],
            candidate_answer=calc.text.strip(),
        )
        row = {
            "q_id": q["id"],
            "question": q["question"],
            "expected_answer": q["expected_answer"],
            "directory_queries": dir_queries,
            "answer": calc.text.strip(),
            "accuracy_score": j["score"],
            "rationale": j.get("rationale", ""),
            "total_latency_ms": round(route.latency_ms + mem_ms + calc.latency_ms, 1),
            "total_tokens": route.total_tokens + mem_toks + calc.total_tokens,
        }
        rows.append(row)
        print(f"  [{i:02d}/{len(qs)}] {q['id']} acc={row['accuracy_score']} tot={row['total_latency_ms']:.0f}ms", flush=True)

    scores = [float(r["accuracy_score"]) for r in rows]
    summary_v3 = {
        "method": f"{args.memo_model} (catalog+exec_calc)",
        "accuracy_pct": round((sum(scores) / len(scores)) * 100.0, 2),
        "full_1_0": sum(1 for s in scores if s == 1.0),
        "partial_0_5": sum(1 for s in scores if s == 0.5),
        "wrong_0_0": sum(1 for s in scores if s == 0.0),
        "mean_total_s": round(sum(r["total_latency_ms"] for r in rows) / len(rows) / 1000.0, 2),
        "mean_tokens": round(sum(r["total_tokens"] for r in rows) / len(rows), 0),
    }
    prev = json.loads(PREV_PATH.read_text(encoding="utf-8")) if PREV_PATH.exists() else {"summary": []}
    payload = {"summary": prev.get("summary", []) + [summary_v3], "details_v3": rows}
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== GLOBAL AGGREGATION SHOWDOWN (WITH MeMo-v3 Global!) ===")
    for s in payload["summary"]:
        print(f"  {s['method']:<36} {s['accuracy_pct']:>6.1f}%  (1.0={s['full_1_0']}, 0.5={s['partial_0_5']}, 0.0={s['wrong_0_0']})  {s['mean_total_s']:.1f}s  {s['mean_tokens']:.0f} tok")
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
