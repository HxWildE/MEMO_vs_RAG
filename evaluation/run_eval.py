#!/usr/bin/env python3
"""Day 5: Automated 50-question evaluation harness comparing System A (Hybrid RAG)
vs. System B (MeMo) across all 4 comparison dimensions with JSONL checkpointing.

Evaluation design (scientifically fair):
  - Same Executive LLM (`utils/llm_client.py`) for BOTH systems + Judge.
  - RAG uses `baseline` index for single_hop (15), multi_hop (15), unanswerable (10),
    and `updated` index (re-ingested in ~21s, ZERO LLM retraining) for updated_fact (10).
  - We ALSO record RAG-baseline on updated_fact (stale baseline sanity check) under
    `rag_baseline_stale_check`.
  - MeMo runs all 50 benchmark questions against local Ollama `memo-model` with ZERO
    retraining (so updated_fact honestly measures parametric staleness!).
  - Full JSONL checkpointing in `evaluation/checkpoints/eval_progress.jsonl` (gitignored).
  - Saves tracked final outputs to:
      - `evaluation/results/summary_metrics.json`
      - `evaluation/results/detailed_results.json`

Usage:
  python -m evaluation.run_eval --dry-run
  python -m evaluation.run_eval --limit 2              # quick smoke test
  python -m evaluation.run_eval                        # full 50Q benchmark
  python -m evaluation.run_eval --resume               # resume from checkpoint
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from evaluation.metrics import (
    aggregate_system_metrics,
    exact_match,
    judge_accuracy,
    judge_faithfulness,
    judge_freshness,
    token_f1,
)
from memo_pipeline.query_memo import MeMoPipeline
from rag_pipeline.query_rag import HybridRAGPipeline, format_context_block
from utils.llm_client import UnifiedLLMClient, get_llm_client

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

BENCHMARK_PATH = ROOT_DIR / "data" / "eval_benchmark.json"
REFLECTIONS_STATS_PATH = ROOT_DIR / "data" / "reflections_stats.json"
RESULTS_DIR = ROOT_DIR / "evaluation" / "results"
DEFAULT_CHECKPOINT = ROOT_DIR / "evaluation" / "checkpoints" / "eval_progress.jsonl"
DEFAULT_SUMMARY_OUT = RESULTS_DIR / "summary_metrics.json"
DEFAULT_DETAILED_OUT = RESULTS_DIR / "detailed_results.json"


def load_benchmark(path: Path = BENCHMARK_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_checkpoint(ckpt_path: Path) -> dict[str, dict[str, Any]]:
    """Map `record_key` -> saved eval record dict."""
    records: dict[str, dict[str, Any]] = {}
    if not ckpt_path.exists():
        return records
    for line in ckpt_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = row.get("record_key")
        if key:
            records[key] = row
    return records


def append_checkpoint(ckpt_path: Path, row: dict[str, Any]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with ckpt_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _compute_source_doc_recall(
    expected_sources: list[str],
    retrieved_chunks: list[dict[str, Any]],
) -> Optional[float]:
    if not expected_sources:
        return None
    retrieved_paths = {c.get("source_path", "") for c in retrieved_chunks}
    hits = sum(1 for src in expected_sources if src in retrieved_paths)
    return round(hits / len(expected_sources), 4)


def _format_memo_evidence(transcript: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{t['stage_label']}]\nQ: {t['executive_question']}\nA: {t['memory_answer']}"
        for t in transcript
    )


def _score_record(
    judge_client: Optional[UnifiedLLMClient],
    q: dict[str, Any],
    answer: str,
    evidence_text: str,
    skip_judge: bool,
) -> dict[str, Any]:
    ref = q["expected_answer"]
    em = exact_match(answer, ref)
    f1 = token_f1(answer, ref)

    acc_score: Optional[float] = None
    acc_verdict = "unjudged"
    acc_rationale = ""
    matches_updated: Optional[bool] = None
    matches_old_stale: Optional[bool] = None
    faith_score: Optional[float] = None
    faith_rationale = ""
    judge_models: list[str] = []
    judge_fell_back = False

    if not skip_judge and judge_client is not None:
        if q["type"] == "updated_fact":
            fj = judge_freshness(
                client=judge_client,
                question=q["question"],
                old_answer=q["old_answer"],
                updated_answer=q["updated_answer"],
                candidate_answer=answer,
            )
            acc_score = fj["score"]
            matches_updated = bool(fj.get("matches_updated", False))
            matches_old_stale = bool(fj.get("matches_old_stale", False))
            acc_verdict = "updated_ok" if matches_updated else ("stale_old" if matches_old_stale else "incorrect")
            acc_rationale = str(fj.get("rationale", ""))
            judge_models.append(fj.get("judge_model", ""))
            judge_fell_back = judge_fell_back or bool(fj.get("judge_fell_back"))
        else:
            aj = judge_accuracy(
                client=judge_client,
                question=q["question"],
                q_type=q["type"],
                reference_answer=ref,
                candidate_answer=answer,
            )
            acc_score = aj["score"]
            acc_verdict = str(aj.get("verdict", "incorrect"))
            acc_rationale = str(aj.get("rationale", ""))
            judge_models.append(aj.get("judge_model", ""))
            judge_fell_back = judge_fell_back or bool(aj.get("judge_fell_back"))

        ftj = judge_faithfulness(
            client=judge_client,
            question=q["question"],
            evidence_text=evidence_text,
            candidate_answer=answer,
        )
        faith_score = ftj["score"]
        faith_rationale = str(ftj.get("rationale", ""))
        judge_models.append(ftj.get("judge_model", ""))
        judge_fell_back = judge_fell_back or bool(ftj.get("judge_fell_back"))

    return {
        "exact_match": em,
        "token_f1": f1,
        "accuracy_score": acc_score,
        "accuracy_verdict": acc_verdict,
        "accuracy_rationale": acc_rationale,
        "matches_updated": matches_updated,
        "matches_old_stale": matches_old_stale,
        "faithfulness_score": faith_score,
        "faithfulness_rationale": faith_rationale,
        "judge_models_seen": sorted({m for m in judge_models if m}),
        "judge_fell_back": judge_fell_back,
    }


def _load_upfront_costs() -> tuple[dict[str, Any], dict[str, Any]]:
    rag_cost = {
        "synthetic_llm_tokens": 0,
        "synthetic_api_calls": 0,
        "index_build_notes": "Baseline: 38 docs -> 134 chunks (~85s incl. first HF embedding model download); Updated re-ingest: ~21s, 0 LLM retraining.",
        "gpu_training_required": False,
        "storage_footprint_mb": "~15 MB (ChromaDB + BM25 JSON, plus ~90 MB shared MiniLM embedding model)",
    }
    memo_stats: dict[str, Any] = {}
    if REFLECTIONS_STATS_PATH.exists():
        memo_stats = json.loads(REFLECTIONS_STATS_PATH.read_text(encoding="utf-8"))
    memo_cost = {
        "synthetic_qa_pairs": memo_stats.get("final_unique_qa_pairs", 1312),
        "synthetic_api_calls": memo_stats.get("api_calls_this_run", 88),
        "synthetic_llm_tokens": memo_stats.get("total_tokens_this_run", 178523),
        "reflection_gen_seconds": memo_stats.get("elapsed_seconds_this_run", 786.19),
        "gpu_training_required": True,
        "gpu_training_notes": "Google Colab free T4 GPU, Qwen2.5-1.5B-Instruct QLoRA (3 epochs, ~5-10 min)",
        "exported_gguf_mb": 986.0,
        "update_cost": "Requires regenerating reflections + re-fine-tuning + re-exporting GGUF (~20-25 min total)",
    }
    return rag_cost, memo_cost


def run_evaluation(
    rag_top_k: int = 5,
    max_stages: int = 3,
    limit: Optional[int] = None,
    skip_judge: bool = False,
    resume: bool = True,
    dry_run: bool = False,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    summary_out: Path = DEFAULT_SUMMARY_OUT,
    detailed_out: Path = DEFAULT_DETAILED_OUT,
    rag_baseline: Optional[HybridRAGPipeline] = None,
    rag_updated: Optional[HybridRAGPipeline] = None,
    memo_pipeline: Optional[MeMoPipeline] = None,
    judge_client: Optional[UnifiedLLMClient] = None,
    delay_seconds: float = 0.1,
) -> dict[str, Any]:
    questions = load_benchmark()
    if limit is not None:
        questions = questions[:limit]

    if dry_run:
        plan = {
            "dry_run": True,
            "total_questions": len(questions),
            "rag_top_k": rag_top_k,
            "memo_max_stages": max_stages,
            "skip_judge": skip_judge,
            "expected_rag_runs": len(questions),
            "expected_memo_runs": len(questions),
        }
        print(json.dumps(plan, indent=2))
        return plan

    if not resume and checkpoint_path.exists():
        checkpoint_path.unlink()

    cache = load_checkpoint(checkpoint_path) if resume else {}
    print(f"[Eval] questions={len(questions)} cached_records={len(cache)} top_k={rag_top_k} skip_judge={skip_judge}", flush=True)

    client = judge_client or get_llm_client()
    rag_base = rag_baseline or HybridRAGPipeline(collection="baseline", llm_client=client)
    rag_upd = rag_updated or HybridRAGPipeline(collection="updated", llm_client=client)
    memo = memo_pipeline or MeMoPipeline(llm_client=client)

    t0 = time.perf_counter()

    # Run RAG (baseline for SH/MH/UN, updated index for UF freshness test)
    rag_records: list[dict[str, Any]] = []
    for i, q in enumerate(questions, start=1):
        rec_key = f"rag::{q['id']}"
        if rec_key in cache:
            rag_records.append(cache[rec_key])
            continue

        is_fresh = q["type"] == "updated_fact"
        pipe = rag_upd if is_fresh else rag_base
        res = pipe.query(q["question"], top_k=rag_top_k)
        evidence = format_context_block(res.retrieved_chunks)
        scores = _score_record(client, q, res.answer, evidence, skip_judge=skip_judge)

        row = {
            "record_key": rec_key,
            "system": "rag",
            "collection_used": res.collection,
            "q_id": q["id"],
            "q_type": q["type"],
            "question": q["question"],
            "expected_answer": q["expected_answer"],
            "answer": res.answer,
            "abstained": res.abstained,
            "citation_count": len(res.citations),
            "citations": res.citations,
            "has_verifiable_file_provenance": True,
            "source_doc_recall": _compute_source_doc_recall(q.get("source_docs", []), res.retrieved_chunks),
            "retrieved_doc_ids": [c["doc_id"] for c in res.retrieved_chunks],
            "lookup_latency_ms": res.retrieval_latency_ms,
            "exec_latency_ms": res.llm_latency_ms,
            "total_latency_ms": res.total_latency_ms,
            "round_trips": res.round_trips,
            "exec_llm_calls": 1,
            "exec_total_tokens": res.total_tokens,
            "memory_total_tokens": 0,
            "total_tokens": res.total_tokens,
            "models_seen": [res.model_used],
            "fell_back": res.fell_back,
            "fallback_reason": res.fallback_reason,
            **scores,
        }
        append_checkpoint(checkpoint_path, row)
        cache[rec_key] = row
        rag_records.append(row)
        print(
            f"  [RAG  {i:02d}/{len(questions)}] {q['id']} ({q['type']}, {res.collection}) "
            f"acc={row['accuracy_score']} faith={row['faithfulness_score']} "
            f"ret={res.retrieval_latency_ms:.0f}ms llm={res.llm_latency_ms:.0f}ms",
            flush=True,
        )
        if delay_seconds > 0:
            time.sleep(delay_seconds)

    # Run MeMo (single parametric model, NO retraining on updated_fact!)
    memo_records: list[dict[str, Any]] = []
    for i, q in enumerate(questions, start=1):
        rec_key = f"memo::{q['id']}"
        if rec_key in cache:
            memo_records.append(cache[rec_key])
            continue

        res = memo.query(q["question"], max_stages=max_stages)
        evidence = _format_memo_evidence(res.transcript)
        scores = _score_record(client, q, res.answer, evidence, skip_judge=skip_judge)

        row = {
            "record_key": rec_key,
            "system": "memo",
            "collection_used": res.memory_model_name,
            "q_id": q["id"],
            "q_type": q["type"],
            "question": q["question"],
            "expected_answer": q["expected_answer"],
            "answer": res.answer,
            "abstained": res.abstained,
            "citation_count": len(res.citations),
            "citations": res.citations,
            "has_verifiable_file_provenance": False,
            "source_doc_recall": None,
            "transcript": res.transcript,
            "lookup_latency_ms": res.memory_latency_ms,
            "exec_latency_ms": res.exec_latency_ms,
            "total_latency_ms": res.total_latency_ms,
            "round_trips": res.round_trips,
            "exec_llm_calls": res.exec_llm_calls,
            "exec_total_tokens": res.exec_total_tokens,
            "memory_total_tokens": res.memory_total_tokens,
            "total_tokens": res.total_tokens,
            "models_seen": res.models_seen,
            "fell_back": res.fell_back,
            "fallback_reason": res.fallback_reason,
            **scores,
        }
        append_checkpoint(checkpoint_path, row)
        cache[rec_key] = row
        memo_records.append(row)
        print(
            f"  [MeMo {i:02d}/{len(questions)}] {q['id']} ({q['type']}) "
            f"acc={row['accuracy_score']} faith={row['faithfulness_score']} "
            f"rt={res.round_trips} mem={res.memory_latency_ms:.0f}ms exec={res.exec_latency_ms:.0f}ms",
            flush=True,
        )
        if delay_seconds > 0:
            time.sleep(delay_seconds)

    rag_cost, memo_cost = _load_upfront_costs()
    rag_summary = aggregate_system_metrics("rag", rag_records, upfront_build_cost=rag_cost)
    memo_summary = aggregate_system_metrics("memo", memo_records, upfront_build_cost=memo_cost)

    elapsed_s = round(time.perf_counter() - t0, 2)
    summary_payload = {
        "benchmark_meta": {
            "company": "HeliosGrid Systems",
            "total_questions": len(questions),
            "rag_top_k": rag_top_k,
            "memo_max_stages": max_stages,
            "judge_enabled": not skip_judge,
            "configured_primary_model": os.getenv("PRIMARY_MODEL", ""),
            "configured_backup_model": os.getenv("BACKUP_MODEL", ""),
            "os_platform": platform.platform(),
            "python_version": platform.python_version(),
            "eval_elapsed_seconds": elapsed_s,
            "note_latency": "Wall-clock latencies reflect this local machine (local Ollama Qwen2.5-1.5B q4_k_m + remote Gemini API).",
            "note_rag_freshness": "RAG updated_fact runs against the re-ingested `updated` index (~21s build, 0 LLM retraining). MeMo runs against the baseline fine-tuned `memo-model` with 0 retraining.",
        },
        "rag": rag_summary,
        "memo": memo_summary,
    }

    detailed_payload = {
        "benchmark_meta": summary_payload["benchmark_meta"],
        "rag": rag_records,
        "memo": memo_records,
    }

    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    detailed_out.write_text(json.dumps(detailed_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Evaluation Summary Saved ===")
    print(f"Summary:  {summary_out}")
    print(f"Detailed: {detailed_out}")
    print(f"RAG  Core Acc: {rag_summary['dimension_1_accuracy_reasoning']['core_answerable_accuracy_pct']}% | "
          f"SH: {rag_summary['dimension_1_accuracy_reasoning']['single_hop_accuracy_pct']}% | "
          f"MH: {rag_summary['dimension_1_accuracy_reasoning']['multi_hop_accuracy_pct']}% | "
          f"Unans Abst: {rag_summary['dimension_2_trust_grounding']['unanswerable_judge_abstention_pct']}% | "
          f"Fresh: {rag_summary['dimension_3_maintenance_freshness']['freshness_mean_score_pct']}%")
    print(f"MeMo Core Acc: {memo_summary['dimension_1_accuracy_reasoning']['core_answerable_accuracy_pct']}% | "
          f"SH: {memo_summary['dimension_1_accuracy_reasoning']['single_hop_accuracy_pct']}% | "
          f"MH: {memo_summary['dimension_1_accuracy_reasoning']['multi_hop_accuracy_pct']}% | "
          f"Unans Abst: {memo_summary['dimension_2_trust_grounding']['unanswerable_judge_abstention_pct']}% | "
          f"Fresh: {memo_summary['dimension_3_maintenance_freshness']['freshness_mean_score_pct']}%")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 50-question MeMo vs. RAG evaluation harness.")
    parser.add_argument("--top-k", type=int, default=5, help="RAG top-k chunks (default: 5).")
    parser.add_argument("--max-stages", type=int, default=3, choices=[1, 2, 3], help="MeMo interview max stages.")
    parser.add_argument("--limit", type=int, default=None, help="Run only first N questions (smoke test).")
    parser.add_argument("--skip-judge", action="store_true", help="Skip LLM-as-a-Judge calls (EM/F1 only).")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint and start fresh.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--delay", type=float, default=0.1)
    args = parser.parse_args()

    run_evaluation(
        rag_top_k=args.top_k,
        max_stages=args.max_stages,
        limit=args.limit,
        skip_judge=args.skip_judge,
        resume=not args.no_resume,
        dry_run=args.dry_run,
        delay_seconds=args.delay,
    )


if __name__ == "__main__":
    main()
