#!/usr/bin/env python3
"""20-Question Global Aggregation Benchmark (RAG vs Iterative RAG vs MeMo-3B Consensus).

Tests corpus-wide counts, sums, averages, rankings, min/max, and rollups across
ALL 38 HeliosGrid wiki docs — a regime where `top_k=5` RAG is structurally blind!

Uses exact same Executive LLM & Judge (`gemini-3.5-flash-lite`) with JSONL
checkpointing in `evaluation/checkpoints/global_agg.jsonl` and saves results to
`evaluation/results/global_agg_results.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from evaluation.metrics import judge_accuracy
from memo_pipeline.query_memo import MeMoPipeline
from rag_pipeline.query_rag import HybridRAGPipeline
from rag_pipeline.query_rag_iterative import IterativeRAGPipeline
from utils.llm_client import get_llm_client

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

BENCH_PATH = ROOT_DIR / "data" / "global_agg_benchmark.json"
CKPT_PATH = ROOT_DIR / "evaluation" / "checkpoints" / "global_agg.jsonl"
OUT_PATH = ROOT_DIR / "evaluation" / "results" / "global_agg_results.json"


def _load_ckpt(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            if row.get("key"):
                out[row["key"]] = row
        except json.JSONDecodeError:
            continue
    return out


def _append_ckpt(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    qs = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    client = get_llm_client()
    cache = _load_ckpt(CKPT_PATH)

    rag = HybridRAGPipeline(collection="baseline", llm_client=client)
    rag_iter = IterativeRAGPipeline(collection="baseline", llm_client=client, base_rag=rag)
    memo_3b = MeMoPipeline(memory_model_name="memo-model-3b", llm_client=client)

    runs = [
        ("rag_single_pass", rag, "rag_1"),
        ("rag_iterative", rag_iter, "rag_iter"),
        ("memo_3b_consensus", memo_3b, "memo_cons"),
    ]

    details: dict[str, list[dict[str, Any]]] = {}
    summary: list[dict[str, Any]] = []

    for label, pipe, mode in runs:
        print(f"\n=== Running {label} ({len(qs)} Global Agg Qs) ===", flush=True)
        rows: list[dict[str, Any]] = []
        for i, q in enumerate(qs, start=1):
            key = f"{label}::{q['id']}"
            if key in cache:
                rows.append(cache[key])
                continue

            if mode == "rag_1":
                res = pipe.query(q["question"], top_k=5)
                exec_calls = 1
            elif mode == "rag_iter":
                res = pipe.query(q["question"], top_k=5, max_stages=3)
                exec_calls = res.exec_llm_calls
            else:
                res = pipe.query(q["question"], max_stages=3, strategy="consensus")
                exec_calls = res.exec_llm_calls

            j = judge_accuracy(
                client=client,
                question=q["question"],
                q_type="multi_hop",
                reference_answer=q["expected_answer"],
                candidate_answer=res.answer,
            )
            row = {
                "key": key,
                "method": label,
                "q_id": q["id"],
                "subtype": q["subtype"],
                "question": q["question"],
                "expected_answer": q["expected_answer"],
                "answer": res.answer,
                "abstained": res.abstained,
                "accuracy_score": j["score"],
                "verdict": j.get("verdict", ""),
                "rationale": j.get("rationale", ""),
                "exec_calls": exec_calls,
                "total_latency_ms": res.total_latency_ms,
                "total_tokens": res.total_tokens,
            }
            _append_ckpt(CKPT_PATH, row)
            cache[key] = row
            rows.append(row)
            print(
                f"  [{label} {i:02d}/{len(qs)}] {q['id']} ({q['subtype']}) "
                f"acc={row['accuracy_score']} abst={row['abstained']} tot={row['total_latency_ms']:.0f}ms",
                flush=True,
            )

        details[label] = rows
        scores = [float(r["accuracy_score"]) for r in rows]
        full = sum(1 for s in scores if s == 1.0)
        partial = sum(1 for s in scores if s == 0.5)
        absts = sum(1 for r in rows if r["abstained"])
        summary.append(
            {
                "method": label,
                "accuracy_pct": round((sum(scores) / len(scores)) * 100.0, 2),
                "full_1_0": full,
                "partial_0_5": partial,
                "wrong_0_0": len(scores) - full - partial,
                "abstained_count": absts,
                "mean_exec_calls": round(sum(r["exec_calls"] for r in rows) / len(rows), 2),
                "mean_total_s": round((sum(r["total_latency_ms"] for r in rows) / len(rows)) / 1000.0, 2),
                "mean_tokens": round(sum(r["total_tokens"] for r in rows) / len(rows), 0),
            }
        )

    payload = {"total_questions": len(qs), "summary": summary, "details": details}
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== 20-QUESTION GLOBAL AGGREGATION SHOWDOWN ===")
    print(f"{'Method':<22} {'Acc%':>7} {'1.0':>4} {'0.5':>4} {'0.0':>4} {'Abst':>5} {'ExecC':>6} {'Lat(s)':>7} {'Toks':>6}")
    for s in summary:
        print(
            f"{s['method']:<22} {s['accuracy_pct']:>6.1f}% {s['full_1_0']:>4} "
            f"{s['partial_0_5']:>4} {s['wrong_0_0']:>4} {s['abstained_count']:>5} "
            f"{s['mean_exec_calls']:>6.2f} {s['mean_total_s']:>7.1f} {s['mean_tokens']:>6.0f}"
        )
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
