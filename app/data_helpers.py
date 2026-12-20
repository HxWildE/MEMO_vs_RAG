"""Pure data-loading and comparison helpers for the Streamlit Arena UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT_DIR / "evaluation" / "results" / "summary_metrics.json"
DETAILED_PATH = ROOT_DIR / "evaluation" / "results" / "detailed_results.json"

PRESET_QUESTIONS: list[tuple[str, str, str]] = [
    ("Single-Hop", "What is the PagerDuty escalation key for Team Sentinel?", "baseline"),
    ("Multi-Hop (MH-01)", "Who is the lead and primary office of the team that owns the project remediating INC-2025-041?", "baseline"),
    ("Multi-Hop (MH-04 • MeMo > RAG)", "Which office houses the hardware root module used by the token broker that signs Project Cobalt's audit ledger batches?", "baseline"),
    ("Multi-Hop (MH-05 • MeMo > RAG)", "What is the ack SLA and draft postmortem deadline for incidents of the same severity as INC-2025-014?", "baseline"),
    ("Unanswerable", "What is Nadia Okafor's annual base salary at HeliosGrid Systems?", "baseline"),
    ("Freshness (Updated)", "Who is the current team lead of Team Atlas and what is its headcount?", "updated"),
]


def load_eval_results(
    summary_path: Path = SUMMARY_PATH,
    detailed_path: Path = DETAILED_PATH,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else None
    )
    detailed = (
        json.loads(detailed_path.read_text(encoding="utf-8"))
        if detailed_path.exists()
        else None
    )
    return summary, detailed


def build_comparison_rows(detailed: dict[str, Any]) -> list[dict[str, Any]]:
    """Pair RAG and MeMo records by `q_id` for the Question Explorer table."""
    rag_by_id = {r["q_id"]: r for r in detailed.get("rag", [])}
    memo_by_id = {r["q_id"]: r for r in detailed.get("memo", [])}

    rows: list[dict[str, Any]] = []
    for q_id, rr in rag_by_id.items():
        mr = memo_by_id.get(q_id)
        if not mr:
            continue
        r_acc = float(rr.get("accuracy_score") or 0.0)
        m_acc = float(mr.get("accuracy_score") or 0.0)
        if r_acc > m_acc:
            outcome = "RAG > MeMo"
        elif m_acc > r_acc:
            outcome = "MeMo > RAG"
        elif r_acc == 1.0:
            outcome = "Tie (Both Right)"
        elif r_acc == 0.0:
            outcome = "Tie (Both Wrong)"
        else:
            outcome = "Tie (Partial)"

        rows.append(
            {
                "q_id": q_id,
                "q_type": rr["q_type"],
                "outcome": outcome,
                "rag_acc": r_acc,
                "memo_acc": m_acc,
                "rag_ms": round(float(rr.get("total_latency_ms", 0.0)), 0),
                "memo_ms": round(float(mr.get("total_latency_ms", 0.0)), 0),
                "memo_rt": int(mr.get("round_trips", 0)),
                "rag_tokens": int(rr.get("total_tokens", 0)),
                "memo_tokens": int(mr.get("total_tokens", 0)),
                "question": rr["question"],
                "expected_answer": rr["expected_answer"],
                "rag_record": rr,
                "memo_record": mr,
            }
        )
    return rows


def filter_comparison_rows(
    rows: list[dict[str, Any]],
    q_type: str = "All",
    outcome: str = "All",
) -> list[dict[str, Any]]:
    filtered = rows
    if q_type != "All":
        filtered = [r for r in filtered if r["q_type"] == q_type]
    if outcome != "All":
        filtered = [r for r in filtered if r["outcome"] == outcome]
    return filtered
