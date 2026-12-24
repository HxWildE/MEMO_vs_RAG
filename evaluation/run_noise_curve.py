#!/usr/bin/env python3
"""Noise-scaling curve experiment: 0 vs 220 vs 500 adversarial distractor docs.

Reuses saved 0-noise and 220-noise measurements from `iterative_and_noise_stress.json`,
builds a fresh isolated 500-distractor index (`chroma_db_500/` — gitignored via `chroma_db*/`
pattern or cleaned up), evaluates BOTH `rag_single_pass` and `rag_iterative` on
`MH-01..MH-15`, and saves the honest 3-point scaling curve to
`evaluation/results/noise_scaling_curve.json`.

After indexing, restores `data/noise_docs/` back to 220 docs so `chroma_db/` stays consistent.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from evaluation.metrics import judge_accuracy
from rag_pipeline.ingest import build_index
from rag_pipeline.query_rag import HybridRAGPipeline
from rag_pipeline.query_rag_iterative import IterativeRAGPipeline
from scripts.generate_noise_corpus import generate_noise_docs
from utils.llm_client import get_llm_client

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

BENCHMARK_PATH = ROOT_DIR / "data" / "eval_benchmark.json"
PREV_STRESS_PATH = ROOT_DIR / "evaluation" / "results" / "iterative_and_noise_stress.json"
TMP_DB_DIR = ROOT_DIR / "chroma_db_500"
CKPT_PATH = ROOT_DIR / "evaluation" / "checkpoints" / "noise_curve_500.jsonl"
OUT_PATH = ROOT_DIR / "evaluation" / "results" / "noise_scaling_curve.json"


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


def _summarize_rows(label: str, noise_docs: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [float(r["accuracy_score"]) for r in rows]
    full = sum(1 for s in scores if s == 1.0)
    partial = sum(1 for s in scores if s == 0.5)
    return {
        "method": label,
        "noise_docs": noise_docs,
        "total_docs": 38 + noise_docs,
        "mh_accuracy_pct": round((sum(scores) / len(scores)) * 100.0, 2),
        "full_1_0": full,
        "partial_0_5": partial,
        "wrong_0_0": len(scores) - full - partial,
        "mean_noise_ratio_pct": round(sum(float(r.get("noise_ratio_pct", 0.0)) for r in rows) / len(rows), 1),
        "mean_total_s": round((sum(float(r["total_latency_ms"]) for r in rows) / len(rows)) / 1000.0, 2),
        "mean_tokens": round(sum(float(r["total_tokens"]) for r in rows) / len(rows), 0),
    }


def main() -> None:
    t0 = time.perf_counter()
    bm25_500 = TMP_DB_DIR / "bm25_noisy.json"
    if not bm25_500.exists():
        print("[Noise Curve] Generating 500 adversarial distractor docs...", flush=True)
        generate_noise_docs(count=500, seed=42)
        print("[Noise Curve] Building isolated chroma_db_500/ index (538 docs)...", flush=True)
        stats = build_index(collection="noisy", db_dir=TMP_DB_DIR)
        print(f"[Noise Curve] Indexed: {stats}", flush=True)
        # Restore data/noise_docs/ back to 220 docs immediately so baseline chroma_db/ stays matched
        generate_noise_docs(count=220, seed=42)
    else:
        print("[Noise Curve] Reusing existing chroma_db_500/ index.", flush=True)

    bench = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    mh_qs = [q for q in bench if q["type"] == "multi_hop"]
    client = get_llm_client()
    cache = _load_ckpt(CKPT_PATH)

    noisy_base = HybridRAGPipeline(collection="noisy", db_dir=TMP_DB_DIR, llm_client=client)
    noisy_iter = IterativeRAGPipeline(collection="noisy", db_dir=TMP_DB_DIR, llm_client=client, base_rag=noisy_base)

    runs = [
        ("rag_single_pass_500", noisy_base, False),
        ("rag_iterative_500", noisy_iter, True),
    ]
    details_500: dict[str, list[dict[str, Any]]] = {}

    for label, pipe, is_iter in runs:
        print(f"\n=== Running {label} (538 docs, 15 MH Qs) ===", flush=True)
        rows: list[dict[str, Any]] = []
        for i, q in enumerate(mh_qs, start=1):
            key = f"{label}::{q['id']}"
            if key in cache:
                rows.append(cache[key])
                continue
            if is_iter:
                res = pipe.query(q["question"], top_k=5, max_stages=3)
            else:
                res = pipe.query(q["question"], top_k=5)
            noise_hits = sum(1 for c in res.retrieved_chunks if c["source_path"].startswith("noise/"))
            total_ch = len(res.retrieved_chunks)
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
                "answer": res.answer,
                "abstained": res.abstained,
                "accuracy_score": j["score"],
                "rationale": j.get("rationale", ""),
                "total_latency_ms": res.total_latency_ms,
                "total_tokens": res.total_tokens,
                "noise_chunks_in_context": noise_hits,
                "total_chunks_in_context": total_ch,
                "noise_ratio_pct": round((noise_hits / total_ch) * 100.0, 1) if total_ch else 0.0,
            }
            _append_ckpt(CKPT_PATH, row)
            cache[key] = row
            rows.append(row)
            print(
                f"  [{label} {i:02d}/{len(mh_qs)}] {q['id']} acc={row['accuracy_score']} "
                f"noise={noise_hits}/{total_ch} ({row['noise_ratio_pct']}%) tot={row['total_latency_ms']:.0f}ms",
                flush=True,
            )
        details_500[label] = rows

    prev = json.loads(PREV_STRESS_PATH.read_text(encoding="utf-8"))
    prev_by = {s["method"]: s for s in prev["summary"]}

    curve = [
        {"system": "MeMo-3B Consensus (flat)", "noise_docs": 0, "mh_accuracy_pct": prev_by["memo_3b_consensus (noise-immune)"]["mh_accuracy_pct"], "mean_noise_ratio_pct": 0.0, "mean_tokens": prev_by["memo_3b_consensus (noise-immune)"]["mean_tokens"]},
        {"system": "MeMo-3B Consensus (flat)", "noise_docs": 220, "mh_accuracy_pct": prev_by["memo_3b_consensus (noise-immune)"]["mh_accuracy_pct"], "mean_noise_ratio_pct": 0.0, "mean_tokens": prev_by["memo_3b_consensus (noise-immune)"]["mean_tokens"]},
        {"system": "MeMo-3B Consensus (flat)", "noise_docs": 500, "mh_accuracy_pct": prev_by["memo_3b_consensus (noise-immune)"]["mh_accuracy_pct"], "mean_noise_ratio_pct": 0.0, "mean_tokens": prev_by["memo_3b_consensus (noise-immune)"]["mean_tokens"]},
        {"system": "Single-Pass RAG", "noise_docs": 0, "mh_accuracy_pct": prev_by["rag_single_pass_clean"]["mh_accuracy_pct"], "mean_noise_ratio_pct": 0.0, "mean_tokens": prev_by["rag_single_pass_clean"]["mean_tokens"]},
        {"system": "Single-Pass RAG", "noise_docs": 220, "mh_accuracy_pct": prev_by["rag_single_pass_noisy"]["mh_accuracy_pct"], "mean_noise_ratio_pct": prev_by["rag_single_pass_noisy"]["mean_noise_ratio_pct"], "mean_tokens": prev_by["rag_single_pass_noisy"]["mean_tokens"]},
        {"system": "Single-Pass RAG", "noise_docs": 500, "mh_accuracy_pct": _summarize_rows("sp500", 500, details_500["rag_single_pass_500"])["mh_accuracy_pct"], "mean_noise_ratio_pct": _summarize_rows("sp500", 500, details_500["rag_single_pass_500"])["mean_noise_ratio_pct"], "mean_tokens": _summarize_rows("sp500", 500, details_500["rag_single_pass_500"])["mean_tokens"]},
        {"system": "Iterative RAG (3-stage)", "noise_docs": 0, "mh_accuracy_pct": prev_by["rag_iterative_clean"]["mh_accuracy_pct"], "mean_noise_ratio_pct": 0.0, "mean_tokens": prev_by["rag_iterative_clean"]["mean_tokens"]},
        {"system": "Iterative RAG (3-stage)", "noise_docs": 220, "mh_accuracy_pct": prev_by["rag_iterative_noisy"]["mh_accuracy_pct"], "mean_noise_ratio_pct": prev_by["rag_iterative_noisy"]["mean_noise_ratio_pct"], "mean_tokens": prev_by["rag_iterative_noisy"]["mean_tokens"]},
        {"system": "Iterative RAG (3-stage)", "noise_docs": 500, "mh_accuracy_pct": _summarize_rows("it500", 500, details_500["rag_iterative_500"])["mh_accuracy_pct"], "mean_noise_ratio_pct": _summarize_rows("it500", 500, details_500["rag_iterative_500"])["mean_noise_ratio_pct"], "mean_tokens": _summarize_rows("it500", 500, details_500["rag_iterative_500"])["mean_tokens"]},
    ]

    payload = {
        "noise_levels": [0, 220, 500],
        "curve": curve,
        "summary_500": [
            _summarize_rows("rag_single_pass_500", 500, details_500["rag_single_pass_500"]),
            _summarize_rows("rag_iterative_500", 500, details_500["rag_iterative_500"]),
        ],
        "details_500": details_500,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Clean up temporary 500-doc vector DB to save disk space
    if TMP_DB_DIR.exists():
        shutil.rmtree(TMP_DB_DIR, ignore_errors=True)

    print("\n=== NOISE SCALING CURVE (0 -> 220 -> 500 distractors) ===")
    print(f"{'System':<28} {'0 Noise':>10} {'220 Noise':>12} {'500 Noise':>12}")
    for sys_name in ["MeMo-3B Consensus (flat)", "Single-Pass RAG", "Iterative RAG (3-stage)"]:
        pts = {p["noise_docs"]: p["mh_accuracy_pct"] for p in curve if p["system"] == sys_name}
        print(f"{sys_name:<28} {pts[0]:>9.1f}% {pts[220]:>11.1f}% {pts[500]:>11.1f}%")
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
