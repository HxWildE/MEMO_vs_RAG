#!/usr/bin/env python3
"""No-Retrain Multi-Hop Ablation for System B (MeMo-3B).

Tests 4 inference-time strategies on the 15 `multi_hop` benchmark questions
(`MH-01`..`MH-15`) WITHOUT retraining `memo-model-3b` or modifying the core
baseline `query_memo.py`:

  1. baseline             — loaded from `detailed_results_3b.json` (40.0%, 0 calls)
  2. title_anchor         — Stage 1 MUST describe the entity (title/root cause/summary)
                            BEFORE asking opaque-ID bridge questions
  3. reverse_verify       — After any bridge claim, automatically asks a reverse
                            verification question to catch ID collisions live
  4. combined_4stage      — Title-first anchoring + reverse verification + 4 stages
  5. paraphrase_consensus — Queries `memo-model-3b` with 3 paraphrased variants per
                            stage (temp=0.35 on local Ollama) and lets Executive
                            reconcile consensus before moving to the next hop

Saves results to `evaluation/results/ablation_memo_mh.json` with checkpointing.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from evaluation.metrics import judge_accuracy
from memo_pipeline.constants import MEMORY_MODEL_SYSTEM_PROMPT
from memo_pipeline.query_memo import (
    DEFAULT_OLLAMA_HOST,
    EXEC_SYNTH_SYSTEM,
    _parse_planner_json,
    is_memory_unknown,
)
from utils.llm_client import UnifiedLLMClient, get_llm_client

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

BENCHMARK_PATH = ROOT_DIR / "data" / "eval_benchmark.json"
BASELINE_3B_PATH = ROOT_DIR / "evaluation" / "results" / "detailed_results_3b.json"
DEFAULT_CKPT = ROOT_DIR / "evaluation" / "checkpoints" / "ablation_memo_mh.jsonl"
DEFAULT_OUT = ROOT_DIR / "evaluation" / "results" / "ablation_memo_mh.json"

TITLE_ANCHOR_SYSTEM = """You are the Executive LLM interviewing a small local 3B Memory Model (`memo-model-3b`) about HeliosGrid Systems.
You have NO database or files. NEVER answer from your own pretraining.

CRITICAL STRATEGY — TITLE-FIRST SEMANTIC ANCHORING:
Small models confuse look-alike IDs like INC-2025-014 vs INC-2025-041 vs INC-2026-008!
- Stage 1 (Semantic Anchor): Ask for the FULL description/title/root cause/severity/summary of the main ID or entity FIRST (e.g., "What happened in INC-2026-008? Include its title, date, severity, and root cause.") — do NOT jump straight to "Which project fixed INC-2026-008?"!
- Stage 2+: ALWAYS include the human-readable title/topic you just learned inside every follow-up question (e.g., "Which project remediated INC-2026-008 (False Memory Pressure Evictions)?").
- Keep each question atomic (1 hop at a time).

Return ONLY valid JSON:
- {"action": "ask", "reasoning": "short reason", "memory_question": "atomic question"}
- {"action": "answer", "reasoning": "short reason", "final_answer": "concise final answer"}
If missing, start final_answer with `I cannot answer this based on the memory model.`"""

REVERSE_VERIFY_SYSTEM = """You are the Executive LLM interviewing a small local 3B Memory Model (`memo-model-3b`) about HeliosGrid Systems.
You have NO database or files. NEVER answer from your own pretraining.

CRITICAL STRATEGY — REVERSE SELF-CHECK:
Whenever `memo-model-3b` proposes a link like "X -> Y" (e.g., "INC-2025-041 was remediated by Project Borealis"), DO NOT trust it blindly!
In the transcript you may see an automatic `[Reverse Check]` showing what `memo-model-3b` thinks "Y -> ?".
- If the Reverse Check CONTRADICTS the original ID (e.g., "Project Borealis remediated INC-2025-014", NOT INC-2025-041), that link is a FALSE MEMORY / ID COLLISION! Ask a more specific question using exact context or ask which project fixed the specific incident topic instead of chasing the wrong branch!
- Only proceed along a link once it is consistent.

Return ONLY valid JSON:
- {"action": "ask", "reasoning": "short reason", "memory_question": "atomic question", "reverse_check_question": "optional flipped question to verify the answer, or empty string"}
- {"action": "answer", "reasoning": "short reason", "final_answer": "concise final answer"}"""

COMBINED_SYSTEM = """You are the Executive LLM interviewing a small local 3B Memory Model (`memo-model-3b`) about HeliosGrid Systems.
You have NO database or files. NEVER answer from your own pretraining.

COMBINED STRATEGY (Title-First Anchoring + Reverse Self-Check):
1. Stage 1 MUST ask for the full title/description/root cause/severity/summary of the starting ID or entity so we anchor memory semantically (never bare IDs!).
2. Every follow-up question MUST include that human-readable title/topic.
3. For any bridging link claim (e.g., incident -> project, project -> team), include a `reverse_check_question` (e.g., "Which incident did Project Borealis remediate?").
4. If the `[Reverse Check]` contradicts the starting ID or entity, DO NOT chase the wrong branch — re-probe using the incident/entity's title & root cause!

Return ONLY valid JSON:
- {"action": "ask", "reasoning": "short reason", "memory_question": "atomic question", "reverse_check_question": "optional flipped check question or empty string"}
- {"action": "answer", "reasoning": "short reason", "final_answer": "concise final answer"}"""

CONSENSUS_SYSTEM = """You are the Executive LLM interviewing a small local 3B Memory Model (`memo-model-3b`) about HeliosGrid Systems.
You have NO database or files. NEVER answer from your own pretraining.

STRATEGY — MULTI-PARAPHRASE CONSENSUS:
On each step, provide 3 slightly different phrasings of the same atomic single-hop question (direct wording, full-context wording, and entity-first wording). We will ask all 3 to `memo-model-3b` at slightly varied temperature so you can spot majority consensus and reject one-off ID hallucinations!

Return ONLY valid JSON:
- {"action": "ask", "reasoning": "short reason", "paraphrases": ["phrasing 1", "phrasing 2", "phrasing 3"]}
- {"action": "answer", "reasoning": "short reason", "final_answer": "concise final answer"}"""


def ask_ollama(
    question: str,
    model: str = "memo-model-3b",
    host: str = DEFAULT_OLLAMA_HOST,
    temperature: float = 0.1,
    timeout: float = 90.0,
) -> tuple[str, float, int]:
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": MEMORY_MODEL_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "stream": False,
        "options": {"temperature": temperature},
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(f"{host.rstrip('/')}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ans = str(data.get("message", {}).get("content", "")).strip()
    toks = int(data.get("prompt_eval_count", 0) or 0) + int(data.get("eval_count", 0) or 0)
    return ans, ms, toks


def _parse_json_dict(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not m:
            return {}
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            return {}


def _fmt_transcript(turns: list[dict[str, Any]]) -> str:
    if not turns:
        return "(Empty — ask Stage 1 first.)"
    out: list[str] = []
    for i, t in enumerate(turns, start=1):
        block = f"[Turn {i}]\n  Exec asked: {t['q']}\n  Memory answered: {t['a']}"
        if t.get("reverse_q"):
            block += f"\n  [Reverse Check] Asked: {t['reverse_q']}\n  [Reverse Check] Answered: {t['reverse_a']}"
        if t.get("variants"):
            var_lines = "\n".join(f"    - {v['q']} -> {v['a']}" for v in t["variants"])
            block = f"[Turn {i} — 3-Paraphrase Consensus Probe]\n{var_lines}"
        out.append(block)
    return "\n\n".join(out)


def run_method(
    method: str,
    question: str,
    client: UnifiedLLMClient,
    memo_model: str = "memo-model-3b",
) -> dict[str, Any]:
    if method == "title_anchor":
        sys_prompt, max_stages, do_rev, do_cons = TITLE_ANCHOR_SYSTEM, 3, False, False
    elif method == "reverse_verify":
        sys_prompt, max_stages, do_rev, do_cons = REVERSE_VERIFY_SYSTEM, 3, True, False
    elif method == "combined_4stage":
        sys_prompt, max_stages, do_rev, do_cons = COMBINED_SYSTEM, 4, True, False
    elif method == "paraphrase_consensus":
        sys_prompt, max_stages, do_rev, do_cons = CONSENSUS_SYSTEM, 3, False, True
    else:
        raise ValueError(f"Unknown method: {method}")

    turns: list[dict[str, Any]] = []
    mem_ms = 0.0
    exec_ms = 0.0
    exec_calls = 0
    mem_calls = 0
    total_toks = 0
    final_answer = None

    for stage in range(1, max_stages + 1):
        force_ask = stage == 1
        prompt = (
            f"User Question: {question}\n\n"
            f"Stage {stage} of {max_stages}. "
            f"{'You MUST return action=\"ask\".' if force_ask else 'Return action=\"ask\" or action=\"answer\".'}\n\n"
            f"Transcript:\n{_fmt_transcript(turns)}\n\nJSON only."
        )
        resp = client.generate(prompt=prompt, system_prompt=sys_prompt, temperature=0.0, max_tokens=320)
        exec_calls += 1
        exec_ms += resp.latency_ms
        total_toks += resp.total_tokens

        dec = _parse_json_dict(resp.text)
        action = str(dec.get("action", "ask")).strip().lower()
        if not force_ask and action == "answer" and str(dec.get("final_answer", "")).strip():
            final_answer = str(dec["final_answer"]).strip()
            break

        if do_cons:
            paras = dec.get("paraphrases")
            if not isinstance(paras, list) or not paras:
                mq = str(dec.get("memory_question") or question).strip()
                paras = [mq, f"From HeliosGrid wiki, {mq}", f"Briefly answer: {mq}"]
            paras = [str(p).strip() for p in paras[:3] if str(p).strip()]
            variants = []
            for p_q in paras:
                ans, ms, toks = ask_ollama(p_q, model=memo_model, temperature=0.35)
                mem_calls += 1
                mem_ms += ms
                total_toks += toks
                variants.append({"q": p_q, "a": ans, "ms": ms})
            turns.append({"stage": stage, "q": paras[0], "a": variants[0]["a"], "variants": variants})
        else:
            mq = str(dec.get("memory_question") or question).strip()
            ans, ms, toks = ask_ollama(mq, model=memo_model, temperature=0.1)
            mem_calls += 1
            mem_ms += ms
            total_toks += toks
            entry: dict[str, Any] = {"stage": stage, "q": mq, "a": ans, "ms": ms}

            if do_rev and not is_memory_unknown(ans):
                rev_q = str(dec.get("reverse_check_question", "")).strip()
                if rev_q:
                    r_ans, r_ms, r_toks = ask_ollama(rev_q, model=memo_model, temperature=0.1)
                    mem_calls += 1
                    mem_ms += r_ms
                    total_toks += r_toks
                    entry["reverse_q"] = rev_q
                    entry["reverse_a"] = r_ans
            turns.append(entry)

    if final_answer is None:
        synth_prompt = (
            f"User Question: {question}\n\n"
            f"Complete Interview Transcript:\n{_fmt_transcript(turns)}\n\n"
            "Synthesize the final answer strictly from the transcript above. "
            "If a Reverse Check contradicted an answer or consensus failed, prefer the verified consistent fact."
        )
        s_resp = client.generate(prompt=synth_prompt, system_prompt=EXEC_SYNTH_SYSTEM, temperature=0.0, max_tokens=350)
        exec_calls += 1
        exec_ms += s_resp.latency_ms
        total_toks += s_resp.total_tokens
        final_answer = s_resp.text.strip()

    return {
        "answer": final_answer,
        "transcript": turns,
        "mem_calls": mem_calls,
        "exec_calls": exec_calls,
        "mem_latency_ms": round(mem_ms, 1),
        "exec_latency_ms": round(exec_ms, 1),
        "total_latency_ms": round(mem_ms + exec_ms, 1),
        "total_tokens": total_toks,
    }


def load_ckpt(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            if row.get("key"):
                cache[row["key"]] = row
        except json.JSONDecodeError:
            continue
    return cache


def append_ckpt(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run no-retrain multi-hop ablation on MeMo-3B.")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["title_anchor", "reverse_verify", "combined_4stage", "paraphrase_consensus"],
    )
    parser.add_argument("--memo-model", default="memo-model-3b")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    bench = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    mh_qs = [q for q in bench if q["type"] == "multi_hop"]
    base_3b = json.loads(BASELINE_3B_PATH.read_text(encoding="utf-8"))
    base_mh = [r for r in base_3b["memo"] if r["q_type"] == "multi_hop"]
    rag_mh = [r for r in base_3b["rag"] if r["q_type"] == "multi_hop"]

    if args.no_resume and DEFAULT_CKPT.exists():
        DEFAULT_CKPT.unlink()
    cache = load_ckpt(DEFAULT_CKPT) if not args.no_resume else {}
    client = get_llm_client()

    all_results: dict[str, list[dict[str, Any]]] = {}
    for method in args.methods:
        print(f"\n=== Running method: {method} ({len(mh_qs)} MH Qs) ===", flush=True)
        rows: list[dict[str, Any]] = []
        for i, q in enumerate(mh_qs, start=1):
            key = f"{method}::{q['id']}"
            if key in cache:
                rows.append(cache[key])
                continue
            out = run_method(method, q["question"], client=client, memo_model=args.memo_model)
            j = judge_accuracy(
                client=client,
                question=q["question"],
                q_type="multi_hop",
                reference_answer=q["expected_answer"],
                candidate_answer=out["answer"],
            )
            row = {
                "key": key,
                "method": method,
                "q_id": q["id"],
                "question": q["question"],
                "expected_answer": q["expected_answer"],
                "accuracy_score": j["score"],
                "verdict": j.get("verdict", ""),
                "rationale": j.get("rationale", ""),
                **out,
            }
            append_ckpt(DEFAULT_CKPT, row)
            cache[key] = row
            rows.append(row)
            print(
                f"  [{method} {i:02d}/{len(mh_qs)}] {q['id']} acc={row['accuracy_score']} "
                f"mem_calls={row['mem_calls']} tot={row['total_latency_ms']:.0f}ms",
                flush=True,
            )
        all_results[method] = rows

    def _summarize(label: str, scores: list[float], mem_c: float, exec_c: float, lat_ms: float, toks: float) -> dict[str, Any]:
        exact_wins = sum(1 for s in scores if s == 1.0)
        partial = sum(1 for s in scores if s == 0.5)
        return {
            "method": label,
            "mh_accuracy_pct": round((sum(scores) / len(scores)) * 100.0, 2),
            "full_correct_1_0": exact_wins,
            "partial_0_5": partial,
            "wrong_0_0": len(scores) - exact_wins - partial,
            "mean_mem_calls": round(mem_c, 2),
            "mean_exec_calls": round(exec_c, 2),
            "mean_total_latency_s": round(lat_ms / 1000.0, 2),
            "mean_tokens": round(toks, 0),
        }

    summary = [
        _summarize(
            "rag_single_pass (ref)",
            [float(r["accuracy_score"]) for r in rag_mh],
            0.0, 1.0,
            sum(r["total_latency_ms"] for r in rag_mh) / len(rag_mh),
            sum(r["total_tokens"] for r in rag_mh) / len(rag_mh),
        ),
        _summarize(
            "memo_3b_baseline",
            [float(r["accuracy_score"]) for r in base_mh],
            sum(r["round_trips"] for r in base_mh) / len(base_mh),
            sum(r["exec_llm_calls"] for r in base_mh) / len(base_mh),
            sum(r["total_latency_ms"] for r in base_mh) / len(base_mh),
            sum(r["total_tokens"] for r in base_mh) / len(base_mh),
        ),
    ]
    for method in args.methods:
        rs = all_results[method]
        summary.append(
            _summarize(
                method,
                [float(r["accuracy_score"]) for r in rs],
                sum(r["mem_calls"] for r in rs) / len(rs),
                sum(r["exec_calls"] for r in rs) / len(rs),
                sum(r["total_latency_ms"] for r in rs) / len(rs),
                sum(r["total_tokens"] for r in rs) / len(rs),
            )
        )

    payload = {"summary": summary, "details": all_results}
    DEFAULT_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== No-Retrain MeMo-3B Multi-Hop Ablation (MH-01..MH-15) ===")
    print(f"{'Method':<24} {'Acc%':>7} {'1.0':>4} {'0.5':>4} {'0.0':>4} {'MemC':>5} {'ExecC':>6} {'Lat(s)':>7} {'Toks':>6}")
    for s in summary:
        print(
            f"{s['method']:<24} {s['mh_accuracy_pct']:>6.1f}% {s['full_correct_1_0']:>4} "
            f"{s['partial_0_5']:>4} {s['wrong_0_0']:>4} {s['mean_mem_calls']:>5.2f} "
            f"{s['mean_exec_calls']:>6.2f} {s['mean_total_latency_s']:>7.1f} {s['mean_tokens']:>6.0f}"
        )
    print(f"\nSaved: {DEFAULT_OUT}")


if __name__ == "__main__":
    main()
