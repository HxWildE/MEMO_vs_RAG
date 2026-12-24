#!/usr/bin/env python3
"""Benchmark Iterative Multi-Hop RAG + 220-Doc Adversarial Noise Stress Test.

Compares head-to-head on `MH-01..MH-15` (same Executive & Judge `gemini-3.5-flash-lite`):
  1. rag_single_pass_clean   (saved: 50.0%)
  2. memo_3b_baseline        (saved: 40.0% — immune to noise!)
  3. memo_3b_consensus       (saved: 63.3% — immune to noise!)
  4. rag_iterative_clean     (NEW — gives RAG the same 3-stage loop!)
  5. rag_single_pass_noisy   (NEW — 38 real + 220 adversarial look-alike docs!)
  6. rag_iterative_noisy     (NEW — 3-stage RAG under heavy distractor noise!)

Saves JSONL checkpoints in `evaluation/checkpoints/iter_and_noise.jsonl` and
final results in `evaluation/results/iterative_and_noise_stress.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from evaluation.metrics import judge_accuracy
from rag_pipeline.query_rag import HybridRAGPipeline
from rag_pipeline.query_rag_iterative import IterativeRAGPipeline
from utils.llm_client import get_llm_client

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

BENCHMARK_PATH = ROOT_DIR / "data" / "eval_benchmark.json"
DET_3B_PATH = ROOT_DIR / "evaluation" / "results" / "detailed_results_3b.json"
ABLATION_PATH = ROOT_DIR / "evaluation" / "results" / "ablation_memo_mh.json"
CKPT_PATH = ROOT_DIR / "evaluation" / "checkpoints" / "iter_and_noise.jsonl"
OUT_PATH = ROOT_DIR / "evaluation" / "results" / "iterative_and_noise_stress.json"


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


def _summarize(label: str, scores: list[float], exec_c: float, lat_ms: float, toks: float, ret_ms: float) -> dict[str, Any]:
    full = sum(1 for s in scores if s == 1.0)
    partial = sum(1 for s in scores if s == 0.5)
    return {
        "method": label,
        "mh_accuracy_pct": round((sum(scores) / len(scores)) * 100.0, 2),
        "full_1_0": full,
        "partial_0_5": partial,
        "wrong_0_0": len(scores) - full - partial,
        "mean_exec_calls": round(exec_c, 2),
        "mean_lookup_ms": round(ret_ms, 1),
        "mean_total_s": round(lat_ms / 1000.0, 2),
        "mean_tokens": round(toks, 0),
    }


def main() -> None:
    bench = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    mh_qs = [q for q in bench if q["type"] == "multi_hop"]
    client = get_llm_client()
    cache = _load_ckpt(CKPT_PATH)

    clean_base = HybridRAGPipeline(collection="baseline", llm_client=client)
    noisy_base = HybridRAGPipeline(collection="noisy", llm_client=client)
    clean_iter = IterativeRAGPipeline(collection="baseline", llm_client=client, base_rag=clean_base)
    noisy_iter = IterativeRAGPipeline(collection="noisy", llm_client=client, base_rag=noisy_base)

    runs = [
        ("rag_iterative_clean", clean_iter, True),
        ("rag_single_pass_noisy", noisy_base, False),
        ("rag_iterative_noisy", noisy_iter, True),
    ]

    details: dict[str, list[dict[str, Any]]] = {}
    for label, pipe, is_iter in runs:
        print(f"\n=== Running {label} ({len(mh_qs)} MH Qs) ===", flush=True)
        rows: list[dict[str, Any]] = []
        for i, q in enumerate(mh_qs, start=1):
            key = f"{label}::{q['id']}"
            if key in cache:
                rows.append(cache[key])
                continue
            if is_iter:
                res = pipe.query(q["question"], top_k=5, max_stages=3)
                exec_calls = res.exec_llm_calls
                noise_hits = sum(1 for c in res.retrieved_chunks if c["source_path"].startswith("noise/"))
                total_chunks = len(res.retrieved_chunks)
                trace = res.search_trace
            else:
                res = pipe.query(q["question"], top_k=5)
                exec_calls = 1
                noise_hits = sum(1 for c in res.retrieved_chunks if c["source_path"].startswith("noise/"))
                total_chunks = len(res.retrieved_chunks)
                trace = []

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
                "question": q["question"],
                "expected_answer": q["expected_answer"],
                "answer": res.answer,
                "abstained": res.abstained,
                "accuracy_score": j["score"],
                "verdict": j.get("verdict", ""),
                "rationale": j.get("rationale", ""),
                "exec_calls": exec_calls,
                "round_trips": res.round_trips,
                "retrieval_latency_ms": res.retrieval_latency_ms,
                "total_latency_ms": res.total_latency_ms,
                "total_tokens": res.total_tokens,
                "noise_chunks_in_context": noise_hits,
                "total_chunks_in_context": total_chunks,
                "noise_ratio_pct": round((noise_hits / total_chunks) * 100.0, 1) if total_chunks else 0.0,
                "search_trace": trace,
            }
            _append_ckpt(CKPT_PATH, row)
            cache[key] = row
            rows.append(row)
            print(
                f"  [{label} {i:02d}/{len(mh_qs)}] {q['id']} acc={row['accuracy_score']} "
                f"noise={row['noise_chunks_in_context']}/{row['total_chunks_in_context']} ({row['noise_ratio_pct']}%) "
                f"tot={row['total_latency_ms']:.0f}ms",
                flush=True,
            )
        details[label] = rows

    # Combine with saved baselines for the complete 6-way table!
    det_3b = json.loads(DET_3B_PATH.read_text(encoding="utf-8"))
    ab = json.loads(ABLATION_PATH.read_text(encoding="utf-8"))
    rag_clean_mh = [r for r in det_3b["rag"] if r["q_type"] == "multi_hop"]
    memo_base_mh = [r for r in det_3b["memo"] if r["q_type"] == "multi_hop"]
    memo_cons_mh = ab["details"]["paraphrase_consensus"]

    summary = [
        _summarize(
            "rag_single_pass_clean",
            [float(r["accuracy_score"]) for r in rag_clean_mh],
            1.0,
            sum(r["total_latency_ms"] for r in rag_clean_mh) / len(rag_clean_mh),
            sum(r["total_tokens"] for r in rag_clean_mh) / len(rag_clean_mh),
            sum(r["lookup_latency_ms"] for r in rag_clean_mh) / len(rag_clean_mh),
        ),
        _summarize(
            "memo_3b_baseline (noise-immune)",
            [float(r["accuracy_score"]) for r in memo_base_mh],
            sum(r["exec_llm_calls"] for r in memo_base_mh) / len(memo_base_mh),
            sum(r["total_latency_ms"] for r in memo_base_mh) / len(memo_base_mh),
            sum(r["total_tokens"] for r in memo_base_mh) / len(memo_base_mh),
            sum(r["lookup_latency_ms"] for r in memo_base_mh) / len(memo_base_mh),
        ),
        _summarize(
            "memo_3b_consensus (noise-immune)",
            [float(r["accuracy_score"]) for r in memo_cons_mh],
            sum(r["exec_calls"] for r in memo_cons_mh) / len(memo_cons_mh),
            sum(r["total_latency_ms"] for r in memo_cons_mh) / len(memo_cons_mh),
            sum(r["total_tokens"] for r in memo_cons_mh) / len(memo_cons_mh),
            sum(r["mem_latency_ms"] for r in memo_cons_mh) / len(memo_cons_mh),
        ),
    ]
    for label, _, _ in runs:
        rs = details[label]
        s = _summarize(
            label,
            [float(r["accuracy_score"]) for r in rs],
            sum(r["exec_calls"] for r in rs) / len(rs),
            sum(r["total_latency_ms"] for r in rs) / len(rs),
            sum(r["total_tokens"] for r in rs) / len(rs),
            sum(r["retrieval_latency_ms"] for r in rs) / len(rs),
        )
        s["mean_noise_ratio_pct"] = round(sum(r["noise_ratio_pct"] for r in rs) / len(rs), 1)
        summary.append(s)

    payload = {"noise_docs_added": 220, "total_noisy_corpus_docs": 258, "summary": summary, "details": details}
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== FINAL 6-WAY MULTI-HOP & NOISE STRESS SHOWDOWN (MH-01..MH-15) ===")
    print(f"{'Method':<34} {'Acc%':>7} {'1.0':>4} {'0.5':>4} {'0.0':>4} {'ExecC':>6} {'Noise%':>7} {'Lat(s)':>7} {'Toks':>6}")
    for s in summary:
        nr = f"{s['mean_noise_ratio_pct']:.1f}%" if "mean_noise_ratio_pct" in s else "  0.0%"
        print(
            f"{s['method']:<34} {s['mh_accuracy_pct']:>6.1f}% {s['full_1_0']:>4} "
            f"{s['partial_0_5']:>4} {s['wrong_0_0']:>4} {s['mean_exec_calls']:>6.2f} "
            f"{nr:>7} {s['mean_total_s']:>7.1f} {s['mean_tokens']:>6.0f}"
        )
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
