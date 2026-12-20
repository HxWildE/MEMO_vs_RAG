#!/usr/bin/env python3
"""Day 3: Synthetic Q&A "Reflection" Generator for System B (MeMo).

Converts `data/raw_docs/` (ONLY raw baseline docs — zero access to
`eval_benchmark.json` or `updated_docs/` to prevent data leakage!) into
~1,000–1,500 structured Q&A training pairs covering:
  - direct:     single-doc facts (names, IDs, SLAs, budgets, ports, metrics)
  - reverse:    flipped questions preventing the Reversal Curse
  - multi_hop:  cross-doc questions joining explicitly linked documents
  - abstention: plausible out-of-scope questions teaching `UNKNOWN:` refusal

Features:
  - Uses centralized `utils/llm_client.py` (retries, failover, fairness logs)
  - JSONL checkpointing (`data/reflections_checkpoint.jsonl`) for instant resume
  - Normalized question deduplication
  - Outputs ShareGPT/ChatML JSONL ready for Unsloth QLoRA fine-tuning

Usage:
  python -m memo_pipeline.generate_reflections --dry-run
  python -m memo_pipeline.generate_reflections
  python -m memo_pipeline.generate_reflections --resume --output data/reflections_qa.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from memo_pipeline.constants import MEMORY_MODEL_SYSTEM_PROMPT
from rag_pipeline.text_utils import parse_frontmatter
from utils.llm_client import UnifiedLLMClient, get_llm_client

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

RAW_DOCS_DIR = ROOT_DIR / "data" / "raw_docs"
DEFAULT_OUTPUT = ROOT_DIR / "data" / "reflections_qa.jsonl"
DEFAULT_CHECKPOINT = ROOT_DIR / "data" / "reflections_checkpoint.jsonl"
DEFAULT_STATS = ROOT_DIR / "data" / "reflections_stats.json"

LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+\.md)\)")
JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)

SINGLE_DOC_SYSTEM = """You generate high-precision synthetic Q&A training data ("reflections") to teach a small local memory model every fact inside ONE internal HeliosGrid Systems wiki document.

Return ONLY a valid JSON array of objects. Each object must have exactly these keys:
- "question": string (clear, standalone question naming HeliosGrid / the relevant entity so it is unambiguous without seeing the doc)
- "answer": string (concise, exact factual answer containing verbatim IDs, names, dates, numbers, SLAs, codenames, and linked entity names — include the source doc ID in parentheses if helpful, e.g. `(TEAM-ATLAS)`)
- "kind": one of "direct", "reverse", or "abstention"

Guidelines:
- Do NOT add markdown fences or commentary outside the JSON array.
- Make every answer fully grounded in the provided document. Never invent extra facts.
- For "reverse" items, flip the direction of a fact (e.g., if direct asks "Who leads Team X?", reverse asks "Which team does <Person> lead and where is their office?" or "Which codename corresponds to Project Y?").
- For "abstention" items, ask a plausible internal question about this entity that is genuinely NOT answered in the doc (e.g., personal hobby, exact street address, unreleased 2029 roadmap, internal vendor contract price), and set "answer" to exactly:
  "UNKNOWN: I do not have that information in my memory."
- Avoid duplicate or trivial yes/no questions."""

PAIR_DOC_SYSTEM = """You generate high-precision cross-document Q&A training pairs ("multi-hop reflections") to teach a small local memory model how TWO linked HeliosGrid Systems wiki documents connect.

Return ONLY a valid JSON array of objects. Each object must have exactly these keys:
- "question": string (standalone question connecting entities across BOTH documents)
- "answer": string (concise, factual answer showing the bridge clearly and mentioning key IDs/names from both documents)
- "kind": either "multi_hop" or "reverse_multi_hop"

Guidelines:
- Do NOT add markdown fences or commentary outside the JSON array.
- Every question MUST genuinely combine facts from BOTH Document A and Document B.
- Make roughly 60% "multi_hop" (forward bridge A -> B) and 40% "reverse_multi_hop" (reverse bridge B -> A, preventing the reversal curse).
- Never invent facts not stated in Document A or Document B."""


def load_raw_documents(raw_dir: Path = RAW_DOCS_DIR) -> dict[str, dict[str, Any]]:
    """Load all Markdown docs from `data/raw_docs/` keyed by POSIX relative path."""
    docs: dict[str, dict[str, Any]] = {}
    for md_path in sorted(raw_dir.rglob("*.md")):
        rel = md_path.relative_to(raw_dir).as_posix()
        raw_text = md_path.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(raw_text)
        links: list[str] = []
        for target in LINK_RE.findall(raw_text):
            resolved = (md_path.parent / target).resolve()
            if resolved.exists():
                try:
                    t_rel = resolved.relative_to(raw_dir.resolve()).as_posix()
                    if t_rel != rel and t_rel not in links:
                        links.append(t_rel)
                except ValueError:
                    continue
        docs[rel] = {
            "rel_path": rel,
            "doc_id": meta.get("id", rel),
            "title": meta.get("title", rel),
            "category": meta.get("category", rel.split("/")[0]),
            "body": body,
            "raw_text": raw_text,
            "links": links,
        }
    return docs


def select_linked_pairs(
    docs: dict[str, dict[str, Any]],
    max_pairs: int = 50,
) -> list[tuple[str, str]]:
    """Select diverse, deduplicated undirected cross-document pairs from explicit links.

    Prioritizes cross-category pairs (e.g. incidents <-> projects, projects <-> teams,
    architecture <-> policies) since those drive the richest multi-hop reasoning.
    """
    seen: set[tuple[str, str]] = set()
    cross_cat: list[tuple[str, str]] = []
    same_cat: list[tuple[str, str]] = []

    for src, info in sorted(docs.items()):
        for dst in info["links"]:
            if dst not in docs:
                continue
            key = tuple(sorted((src, dst)))
            if key in seen:
                continue
            seen.add(key)
            if docs[src]["category"] != docs[dst]["category"]:
                cross_cat.append((src, dst))
            else:
                same_cat.append((src, dst))

    ordered = cross_cat + same_cat
    return ordered[:max_pairs]


def parse_qa_json(raw_text: str) -> list[dict[str, str]]:
    """Extract and validate a JSON array of `{question, answer, kind}` dicts."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = JSON_ARRAY_RE.search(cleaned)
        if not match:
            return []
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []

    if not isinstance(parsed, list):
        return []

    valid: list[dict[str, str]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        q = str(item.get("question", "")).strip()
        a = str(item.get("answer", "")).strip()
        kind = str(item.get("kind", "direct")).strip().lower()
        if not q or not a:
            continue
        if len(q) < 10 or len(a) < 2:
            continue
        if kind not in {"direct", "reverse", "multi_hop", "reverse_multi_hop", "abstention"}:
            kind = "direct"
        valid.append({"question": q, "answer": a, "kind": kind})
    return valid


def normalize_question(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", q.lower())).strip()


def load_checkpoint(checkpoint_path: Path) -> tuple[set[str], list[dict[str, Any]]]:
    """Load already-completed task keys and generated Q&A records from JSONL."""
    completed_tasks: set[str] = set()
    records: list[dict[str, Any]] = []
    if not checkpoint_path.exists():
        return completed_tasks, records

    for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        task_key = row.get("task_key")
        if task_key:
            completed_tasks.add(task_key)
        if row.get("question") and row.get("answer"):
            records.append(row)
    return completed_tasks, records


def append_checkpoint(checkpoint_path: Path, rows: list[dict[str, Any]]) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def to_training_record(record: dict[str, Any]) -> dict[str, Any]:
    """Convert raw QA reflection into ChatML `messages` JSONL format for Unsloth."""
    return {
        "messages": [
            {"role": "system", "content": MEMORY_MODEL_SYSTEM_PROMPT},
            {"role": "user", "content": record["question"]},
            {"role": "assistant", "content": record["answer"]},
        ],
        "metadata": {
            "kind": record["kind"],
            "sources": record["sources"],
            "task_key": record["task_key"],
            "model_used": record.get("model_used", ""),
        },
    }


def _build_single_doc_prompt(doc: dict[str, Any], n_direct: int, n_reverse: int, n_abstain: int) -> str:
    total = n_direct + n_reverse + n_abstain
    return (
        f"Generate exactly {total} high-quality Q&A reflections from this HeliosGrid Systems document:\n"
        f"- {n_direct} \"direct\" factual questions (cover EVERY name, ID, codename, date, port, SLA, budget, metric, owner, rule, root cause, and linked doc reference)\n"
        f"- {n_reverse} \"reverse\" questions (flipped direction to prevent the reversal curse)\n"
        f"- {n_abstain} \"abstention\" questions (plausible questions NOT answered by the document; answer must be exactly `UNKNOWN: I do not have that information in my memory.`)\n\n"
        f"Document ID: {doc['doc_id']}\n"
        f"Path: {doc['rel_path']}\n"
        f"Title: {doc['title']}\n\n"
        f"---\n{doc['body']}\n---"
    )


def _build_pair_doc_prompt(
    doc_a: dict[str, Any],
    doc_b: dict[str, Any],
    n_pairs: int,
) -> str:
    n_fwd = max(1, (n_pairs * 3) // 5)
    n_rev = max(1, n_pairs - n_fwd)
    return (
        f"Generate exactly {n_pairs} cross-document Q&A pairs combining BOTH documents below:\n"
        f"- {n_fwd} \"multi_hop\" questions (bridging Document A -> Document B)\n"
        f"- {n_rev} \"reverse_multi_hop\" questions (bridging Document B -> Document A)\n\n"
        f"=== DOCUMENT A ({doc_a['doc_id']} | {doc_a['rel_path']}) ===\n{doc_a['body']}\n\n"
        f"=== DOCUMENT B ({doc_b['doc_id']} | {doc_b['rel_path']}) ===\n{doc_b['body']}\n"
    )


def _call_with_retry(
    client: UnifiedLLMClient,
    prompt: str,
    system_prompt: str,
    expected_min: int,
    max_parse_retries: int = 2,
    sleep_seconds: float = 0.2,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Call LLM client and retry cleanly if JSON parsing yields too few pairs."""
    last_meta: dict[str, Any] = {}
    best: list[dict[str, str]] = []
    for attempt in range(max_parse_retries + 1):
        resp = client.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.3 if attempt == 0 else 0.1,
            max_tokens=4096,
        )
        last_meta = {
            "model_used": resp.model_used,
            "key_slot": resp.key_slot,
            "fell_back": resp.fell_back,
            "total_tokens": resp.total_tokens,
            "latency_ms": resp.latency_ms,
        }
        items = parse_qa_json(resp.text)
        if len(items) > len(best):
            best = items
        if len(best) >= expected_min:
            return best, last_meta
        if sleep_seconds > 0:
            time.sleep(sleep_seconds * (attempt + 1))
    return best, last_meta


def generate_reflections(
    output_path: Path = DEFAULT_OUTPUT,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    stats_path: Path = DEFAULT_STATS,
    llm_client: Optional[UnifiedLLMClient] = None,
    n_direct: int = 14,
    n_reverse: int = 8,
    n_abstain: int = 2,
    n_cross_per_pair: int = 8,
    max_pairs: int = 50,
    max_docs: Optional[int] = None,
    skip_pairs: bool = False,
    resume: bool = True,
    delay_seconds: float = 0.2,
    dry_run: bool = False,
) -> dict[str, Any]:
    docs = load_raw_documents()
    doc_keys = sorted(docs.keys())
    if max_docs is not None:
        doc_keys = doc_keys[:max_docs]

    pairs = [] if skip_pairs else select_linked_pairs(docs, max_pairs=max_pairs)
    expected_single = len(doc_keys) * (n_direct + n_reverse + n_abstain)
    expected_pair = len(pairs) * n_cross_per_pair

    if dry_run:
        plan = {
            "dry_run": True,
            "docs_selected": len(doc_keys),
            "linked_pairs_selected": len(pairs),
            "estimated_single_doc_qa": expected_single,
            "estimated_cross_doc_qa": expected_pair,
            "estimated_total_qa": expected_single + expected_pair,
            "sample_pairs": pairs[:5],
        }
        print(json.dumps(plan, indent=2))
        return plan

    client = llm_client or get_llm_client()

    if not resume and checkpoint_path.exists():
        checkpoint_path.unlink()

    completed_tasks, all_records = load_checkpoint(checkpoint_path) if resume else (set(), [])
    print(
        f"[Reflections] docs={len(doc_keys)} pairs={len(pairs)} "
        f"already_done_tasks={len(completed_tasks)} existing_records={len(all_records)}"
    )

    t0 = time.perf_counter()
    total_tokens = 0
    fallback_calls = 0
    api_calls = 0
    model_counter: Counter[str] = Counter()

    # Pass 1: Single-document direct + reverse + abstention
    for i, rel in enumerate(doc_keys, start=1):
        task_key = f"doc::{rel}"
        if task_key in completed_tasks:
            continue
        doc = docs[rel]
        prompt = _build_single_doc_prompt(doc, n_direct=n_direct, n_reverse=n_reverse, n_abstain=n_abstain)
        items, meta = _call_with_retry(
            client=client,
            prompt=prompt,
            system_prompt=SINGLE_DOC_SYSTEM,
            expected_min=max(6, (n_direct + n_reverse) // 2),
        )
        api_calls += 1
        total_tokens += meta.get("total_tokens", 0)
        if meta.get("fell_back"):
            fallback_calls += 1
        model_counter[meta.get("model_used", "unknown")] += 1

        rows = [
            {
                "task_key": task_key,
                "question": it["question"],
                "answer": it["answer"],
                "kind": it["kind"],
                "sources": [rel],
                "model_used": meta.get("model_used", ""),
                "fell_back": bool(meta.get("fell_back", False)),
            }
            for it in items
        ]
        if rows:
            append_checkpoint(checkpoint_path, rows)
            all_records.extend(rows)
            completed_tasks.add(task_key)
        print(
            f"  [Pass 1 {i:02d}/{len(doc_keys)}] {doc['doc_id']} -> +{len(rows)} Q&As "
            f"(model={meta.get('model_used')}, {meta.get('latency_ms', 0):.0f}ms, toks={meta.get('total_tokens', 0)})",
            flush=True,
        )
        if delay_seconds > 0:
            time.sleep(delay_seconds)

    # Pass 2: Cross-document multi-hop + reverse multi-hop
    for j, (src, dst) in enumerate(pairs, start=1):
        task_key = f"pair::{src}||{dst}"
        if task_key in completed_tasks:
            continue
        doc_a, doc_b = docs[src], docs[dst]
        prompt = _build_pair_doc_prompt(doc_a, doc_b, n_pairs=n_cross_per_pair)
        items, meta = _call_with_retry(
            client=client,
            prompt=prompt,
            system_prompt=PAIR_DOC_SYSTEM,
            expected_min=max(3, n_cross_per_pair // 2),
        )
        api_calls += 1
        total_tokens += meta.get("total_tokens", 0)
        if meta.get("fell_back"):
            fallback_calls += 1
        model_counter[meta.get("model_used", "unknown")] += 1

        rows = [
            {
                "task_key": task_key,
                "question": it["question"],
                "answer": it["answer"],
                "kind": it["kind"],
                "sources": [src, dst],
                "model_used": meta.get("model_used", ""),
                "fell_back": bool(meta.get("fell_back", False)),
            }
            for it in items
        ]
        if rows:
            append_checkpoint(checkpoint_path, rows)
            all_records.extend(rows)
            completed_tasks.add(task_key)
        print(
            f"  [Pass 2 {j:02d}/{len(pairs)}] {doc_a['doc_id']} <-> {doc_b['doc_id']} -> +{len(rows)} Q&As "
            f"(model={meta.get('model_used')}, {meta.get('latency_ms', 0):.0f}ms, toks={meta.get('total_tokens', 0)})",
            flush=True,
        )
        if delay_seconds > 0:
            time.sleep(delay_seconds)

    # Deduplicate by normalized question text
    seen_q: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for rec in all_records:
        nq = normalize_question(rec["question"])
        if not nq or nq in seen_q:
            continue
        seen_q.add(nq)
        deduped.append(rec)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in deduped:
            fh.write(json.dumps(to_training_record(rec), ensure_ascii=False) + "\n")

    kind_counts = Counter(r["kind"] for r in deduped)
    elapsed_s = round(time.perf_counter() - t0, 2)
    stats = {
        "output_path": str(output_path.relative_to(ROOT_DIR)) if output_path.is_relative_to(ROOT_DIR) else str(output_path),
        "raw_docs_used": len(doc_keys),
        "linked_pairs_used": len(pairs),
        "raw_records_before_dedup": len(all_records),
        "final_unique_qa_pairs": len(deduped),
        "kind_breakdown": dict(kind_counts),
        "api_calls_this_run": api_calls,
        "fallback_calls_this_run": fallback_calls,
        "total_tokens_this_run": total_tokens,
        "models_used_this_run": dict(model_counter),
        "elapsed_seconds_this_run": elapsed_s,
    }
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("\n=== Reflection Generation Complete ===")
    print(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Q&A reflections for MeMo fine-tuning.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--n-direct", type=int, default=14)
    parser.add_argument("--n-reverse", type=int, default=8)
    parser.add_argument("--n-abstain", type=int, default=2)
    parser.add_argument("--n-cross", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=50)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--skip-pairs", action="store_true")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint and start fresh.")
    parser.add_argument("--delay", type=float, default=0.2, help="Sleep seconds between LLM calls.")
    parser.add_argument("--dry-run", action="store_true", help="Print generation plan without calling any LLM.")
    args = parser.parse_args()

    generate_reflections(
        output_path=args.output,
        checkpoint_path=args.checkpoint,
        stats_path=args.stats,
        n_direct=args.n_direct,
        n_reverse=args.n_reverse,
        n_abstain=args.n_abstain,
        n_cross_per_pair=args.n_cross,
        max_pairs=args.max_pairs,
        max_docs=args.max_docs,
        skip_pairs=args.skip_pairs,
        resume=not args.no_resume,
        delay_seconds=args.delay,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
