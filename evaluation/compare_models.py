#!/usr/bin/env python3
"""Compare two or more saved `summary_metrics*.json` runs (e.g., RAG vs MeMo-1.5B vs MeMo-3B).

Usage:
  python -m evaluation.compare_models evaluation/results/summary_metrics.json
  python -m evaluation.compare_models summary_1.5b.json summary_3b.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def extract_columns(summary_paths: list[Path]) -> list[tuple[str, dict[str, Any]]]:
    """Return ordered `(label, system_summary_dict)` pairs (RAG once + each MeMo run)."""
    columns: list[tuple[str, dict[str, Any]]] = []
    rag_added = False
    for path in summary_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not rag_added and "rag" in data:
            columns.append(("Hybrid RAG", data["rag"]))
            rag_added = True
        if "memo" in data:
            stem = path.stem.replace("summary_metrics", "").strip("_-")
            label = f"MeMo ({stem})" if stem else "MeMo"
            columns.append((label, data["memo"]))
    return columns


def format_comparison_markdown(columns: list[tuple[str, dict[str, Any]]]) -> str:
    """Build a crisp Markdown comparison table across all 4 dimensions."""
    if not columns:
        return "No valid evaluation summaries provided."

    metrics_spec: list[tuple[str, str]] = [
        ("Overall Acc (50 Qs)", "d1.overall_accuracy_all_pct"),
        ("Single-Hop Acc (15 Qs)", "d1.single_hop_accuracy_pct"),
        ("Multi-Hop Acc (15 Qs)", "d1.multi_hop_accuracy_pct"),
        ("Token F1 (Core)", "d1.core_mean_token_f1_pct"),
        ("Unanswerable Abstention", "d2.unanswerable_judge_abstention_pct"),
        ("Faithfulness", "d2.faithfulness_pct"),
        ("Verifiable File Provenance", "d2.verifiable_file_provenance_pct"),
        ("Freshness Strict Pass", "d3.freshness_strict_pass_pct"),
        ("Stale Old-Answer Rate", "d3.stale_old_answer_rate_pct"),
        ("Mean Round-Trips", "arch.mean_round_trips"),
        ("Mean Exec LLM Calls", "arch.mean_exec_llm_calls"),
        ("Mean Total Tokens", "arch.mean_total_tokens"),
        ("Lookup Latency Mean (ms)", "lat.lookup_mean_ms"),
        ("Total Latency Mean (ms)", "lat.total_mean_ms"),
    ]

    def _lookup(sys_dict: dict[str, Any], path: str) -> str:
        section, key = path.split(".", 1)
        if section == "d1":
            val = sys_dict["dimension_1_accuracy_reasoning"][key]
            return f"{val:.1f}%"
        if section == "d2":
            val = sys_dict["dimension_2_trust_grounding"][key]
            return f"{val:.1f}%"
        if section == "d3":
            val = sys_dict["dimension_3_maintenance_freshness"][key]
            return f"{val:.1f}%"
        if section == "arch":
            val = sys_dict["dimension_4_systems_engineering"]["architectural"][key]
            return f"{val:.2f}" if "round" in key or "calls" in key else f"{val:.0f}"
        val = sys_dict["dimension_4_systems_engineering"]["wall_clock_latency_ms"][key]
        return f"{val:.1f}"

    headers = ["Metric"] + [lbl for lbl, _ in columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| :--- | " + " | ".join(["---:"] * len(columns)) + " |",
    ]
    for label, spec in metrics_spec:
        row = [label] + [_lookup(sys_d, spec) for _, sys_d in columns]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print Markdown comparison table for saved summary JSON files.")
    parser.add_argument("summaries", nargs="+", type=Path, help="One or more summary_metrics*.json paths.")
    args = parser.parse_args()

    cols = extract_columns(args.summaries)
    print(format_comparison_markdown(cols))


if __name__ == "__main__":
    main()
