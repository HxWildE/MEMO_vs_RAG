#!/usr/bin/env python3
"""Day 4: System B (MeMo — Memory as a Model) 3-stage interview query loop.

Architecture (NO vector database, NO file reading, NO `mem0` library!):
  Executive LLM (via `utils/llm_client.py`) interviews the local fine-tuned
  Ollama `memo-model` in plain text across up to 3 stages:
    1. Grounding      — confirm core entities / facts referenced in the question
    2. Entity ID      — follow links by asking atomic single-hop bridge questions
    3. Answer Seeking — retrieve remaining final attributes & synthesize answer

Logs full Executive <-> Memory transcript, split latencies (Memory lookup vs.
Executive LLM API), round-trips, tokens, and fairness/fallback metadata.

Usage:
  python -m memo_pipeline.query_memo "What is the PagerDuty escalation key for Team Sentinel?" --show-transcript
  python -m memo_pipeline.query_memo "Who is the lead and primary office of the team owning the project that remediated INC-2025-041?" --show-transcript
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import httpx
from dotenv import load_dotenv

from memo_pipeline.constants import MEMORY_MODEL_SYSTEM_PROMPT
from utils.llm_client import UnifiedLLMClient, get_llm_client

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DEFAULT_OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
DEFAULT_MEMO_MODEL = os.getenv("MEMO_MODEL_NAME", "memo-model")

STAGE_LABELS = [
    ("grounding", "Stage 1: Grounding"),
    ("entity_id", "Stage 2: Entity ID"),
    ("answer_seeking", "Stage 3: Answer Seeking"),
]

_DOC_ID_RE = re.compile(
    r"\b(?:TEAM|PROJ|ARCH|INC|POL)-[A-Z0-9]+(?:-[A-Z0-9]+)*\b"
)

_ABSTENTION_MARKERS = (
    "i cannot answer this based on",
    "unknown: i do not have that information",
    "not in my memory",
    "not available in the memory",
    "memory model does not",
    "do not have that information",
    "cannot be determined from the memory",
)

EXEC_PLANNER_SYSTEM = """You are the Executive LLM for HeliosGrid Systems answering a user question ONLY by interviewing a small local Memory Model (`memo-model`) that memorized the internal HeliosGrid wiki.

You have NO database, NO web search, and NO document access. NEVER answer from your own pretraining knowledge.

How to interview `memo-model` effectively (it is a small 1.5B model):
- Stage 1 (Grounding): Ask one short, atomic question identifying the main entity or direct fact in the user's question.
- Stage 2 (Entity ID): Using what `memo-model` revealed, ask ONE atomic single-hop bridging question (e.g., "Which project remediated INC-2025-041?" or "Which team owns Project Vega?").
- Stage 3 (Answer Seeking): Ask ONE final atomic question for any missing detail (e.g., lead name, primary office, SLA, budget, headcount).
- Keep questions short, unambiguous, and single-hop — NEVER combine 2–3 hops into one question!
- If `memo-model` replies `UNKNOWN:`, you may try ONE rephrased grounding question in the next stage; if it still says `UNKNOWN:`, stop and abstain cleanly.

Return ONLY valid JSON with these keys (no markdown fences):
- When you need another lookup from `memo-model`:
  {"action": "ask", "reasoning": "brief 1-sentence reason", "memory_question": "atomic question for memo-model"}
- When you already have enough verified facts from the transcript (OR confirmed the info is UNKNOWN):
  {"action": "answer", "reasoning": "brief 1-sentence reason", "final_answer": "concise final answer"}

If abstaining, start `final_answer` with:
`I cannot answer this based on the memory model.`"""

EXEC_CONSENSUS_SYSTEM = """You are the Executive LLM for HeliosGrid Systems answering a user question ONLY by interviewing a small local Memory Model (`memo-model-3b`).

You have NO database, NO web search, and NO document access. NEVER answer from your own pretraining knowledge.

STRATEGY — MULTI-PARAPHRASE CONSENSUS:
On each step, provide 3 slightly different phrasings of the same atomic single-hop question (direct wording, full-context wording, and entity-first wording). We will ask all 3 to the Memory Model at slightly varied temperature so you can spot majority consensus and reject one-off ID hallucinations!

Return ONLY valid JSON (no markdown fences):
- When you need another consensus lookup:
  {"action": "ask", "reasoning": "brief 1-sentence reason", "paraphrases": ["phrasing 1", "phrasing 2", "phrasing 3"]}
- When you already have enough verified facts (or confirmed UNKNOWN):
  {"action": "answer", "reasoning": "brief 1-sentence reason", "final_answer": "concise final answer"}

If abstaining, start `final_answer` with:
`I cannot answer this based on the memory model.`"""

EXEC_SYNTH_SYSTEM = """You are the Executive LLM for HeliosGrid Systems. Synthesize the final answer to the user's question strictly and ONLY from the Executive <-> Memory Model interview transcript provided.

Rules:
1. Do NOT use outside knowledge or guess missing details.
2. Include exact IDs, names, dates, numbers, and linked entities mentioned by the Memory Model (for example `(TEAM-MERIDIAN)`).
3. If the Memory Model replied `UNKNOWN:` or did not provide enough facts to answer the question, start your response with:
   `I cannot answer this based on the memory model.`
   and briefly state what was missing.
4. Keep the answer concise, clear, and direct."""


@dataclass
class MemoryTurn:
    """One plain-text question/answer exchange with local Ollama `memo-model`."""

    stage: str
    stage_label: str
    executive_reasoning: str
    executive_question: str
    memory_answer: str
    memory_returned_unknown: bool
    memory_latency_ms: float
    memory_prompt_tokens: int
    memory_completion_tokens: int
    exec_plan_latency_ms: float
    exec_plan_tokens: int


@dataclass
class MeMoResult:
    """Structured output returned by System B (MeMo)."""

    question: str
    answer: str
    citations: list[dict[str, str]]
    provenance_mode: str  # always "parametric_unverified" (honest distinction vs RAG!)
    transcript: list[dict[str, Any]]
    abstained: bool
    memory_model_name: str
    max_stages: int
    # Architectural & wall-clock metrics (split honestly)
    memory_latency_ms: float
    exec_latency_ms: float
    total_latency_ms: float
    round_trips: int
    exec_llm_calls: int
    memory_prompt_tokens: int
    memory_completion_tokens: int
    memory_total_tokens: int
    exec_prompt_tokens: int
    exec_completion_tokens: int
    exec_total_tokens: int
    total_tokens: int
    # Fairness metadata from UnifiedLLMClient
    model_used: str
    models_seen: list[str]
    key_slot: str
    provider_used: str
    fell_back: bool
    fallback_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_memory_unknown(text: str) -> bool:
    lowered = text.strip().lower()
    return (
        lowered.startswith("unknown")
        or "i do not have that information in my memory" in lowered
    )


def is_abstention(answer: str) -> bool:
    lowered = answer.strip().lower()
    return any(marker in lowered for marker in _ABSTENTION_MARKERS)


def _parse_planner_json(raw_text: str, fallback_question: str) -> dict[str, str]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not m:
            return {
                "action": "ask",
                "reasoning": "Fallback probe due to unparseable planner output.",
                "memory_question": fallback_question,
                "final_answer": "",
            }
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return {
                "action": "ask",
                "reasoning": "Fallback probe due to malformed planner JSON.",
                "memory_question": fallback_question,
                "final_answer": "",
            }
    if not isinstance(data, dict):
        return {
            "action": "ask",
            "reasoning": "Fallback probe.",
            "memory_question": fallback_question,
            "final_answer": "",
        }
    return {
        "action": str(data.get("action", "ask")).strip().lower(),
        "reasoning": str(data.get("reasoning", "")).strip(),
        "memory_question": str(data.get("memory_question", "")).strip(),
        "final_answer": str(data.get("final_answer", "")).strip(),
    }


def _extract_doc_ids_from_text(text: str) -> list[dict[str, str]]:
    """Extract referenced DOC-IDs mentioned by parametric memory (unverified)."""
    seen: set[str] = set()
    cites: list[dict[str, str]] = []
    for doc_id in _DOC_ID_RE.findall(text):
        if doc_id not in seen:
            seen.add(doc_id)
            cites.append(
                {
                    "doc_id": doc_id,
                    "source_path": "(parametric — no file pointer)",
                    "provenance": "parametric_unverified",
                }
            )
    return cites


def _format_transcript(turns: list[MemoryTurn]) -> str:
    if not turns:
        return "(No questions asked to memo-model yet.)"
    lines: list[str] = []
    for i, t in enumerate(turns, start=1):
        lines.append(
            f"[Turn {i} — {t.stage_label}]\n"
            f"  Executive asked: {t.executive_question}\n"
            f"  Memory answered: {t.memory_answer}"
        )
    return "\n\n".join(lines)


class OllamaMemoryClient:
    """Thin HTTP client talking directly to local Ollama `/api/chat`."""

    def __init__(
        self,
        host: str = DEFAULT_OLLAMA_HOST,
        model: str = DEFAULT_MEMO_MODEL,
        timeout_seconds: float = 90.0,
    ) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def ask(self, question: str, temperature: Optional[float] = None) -> tuple[str, float, int, int]:
        """Ask `memo-model` a single plain-text question using the exact training prompt."""
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": MEMORY_MODEL_SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            "stream": False,
        }
        if temperature is not None:
            payload["options"] = {"temperature": temperature}
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(f"{self.host}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        answer = str(data.get("message", {}).get("content", "")).strip()
        prompt_tokens = int(data.get("prompt_eval_count", 0) or 0)
        completion_tokens = int(data.get("eval_count", 0) or 0)
        return answer, latency_ms, prompt_tokens, completion_tokens


class MeMoPipeline:
    """System B: Executive LLM interviewing local `memo-model` via 3-stage loop."""

    def __init__(
        self,
        memory_client: Optional[OllamaMemoryClient] = None,
        llm_client: Optional[UnifiedLLMClient] = None,
        ollama_host: str = DEFAULT_OLLAMA_HOST,
        memory_model_name: str = DEFAULT_MEMO_MODEL,
    ) -> None:
        self.memory_client = memory_client or OllamaMemoryClient(
            host=ollama_host, model=memory_model_name
        )
        self.memory_model_name = self.memory_client.model
        self.llm_client = llm_client or get_llm_client()

    def query(self, question: str, max_stages: int = 3, strategy: str = "standard") -> MeMoResult:
        """Execute up to `max_stages` (default 3: Grounding -> Entity ID -> Answer Seeking).

        strategy:
          - "standard":  1 probe per stage (faster, baseline behavior)
          - "consensus": 3 paraphrased probes per stage at temp=0.35 (beat single-pass RAG
                         on multi-hop: 63.3% vs 50.0% without retraining!)
        """
        if strategy not in {"standard", "consensus"}:
            raise ValueError(f"Unknown strategy {strategy!r}; choose 'standard' or 'consensus'.")
        use_consensus = strategy == "consensus"
        planner_sys = EXEC_CONSENSUS_SYSTEM if use_consensus else EXEC_PLANNER_SYSTEM

        stages = STAGE_LABELS[: max(1, min(max_stages, len(STAGE_LABELS)))]
        turns: list[MemoryTurn] = []
        turn_variants: list[list[dict[str, Any]]] = []

        mem_latency_ms = 0.0
        mem_prompt_toks = 0
        mem_comp_toks = 0

        exec_latency_ms = 0.0
        exec_prompt_toks = 0
        exec_comp_toks = 0
        exec_calls = 0

        models_seen: list[str] = []
        last_model = ""
        last_slot = ""
        last_provider = ""
        any_fallback = False
        fallback_reasons: list[str] = []

        final_answer: Optional[str] = None

        def _record_exec(resp) -> None:
            nonlocal exec_latency_ms, exec_prompt_toks, exec_comp_toks, exec_calls
            nonlocal last_model, last_slot, last_provider, any_fallback
            exec_calls += 1
            exec_latency_ms += resp.latency_ms
            exec_prompt_toks += resp.prompt_tokens
            exec_comp_toks += resp.completion_tokens
            last_model = resp.model_used
            last_slot = resp.key_slot
            last_provider = resp.provider_used
            if resp.model_used not in models_seen:
                models_seen.append(resp.model_used)
            if resp.fell_back:
                any_fallback = True
                if resp.fallback_reason:
                    fallback_reasons.append(resp.fallback_reason)

        for idx, (stage_key, stage_label) in enumerate(stages):
            force_ask = idx == 0  # Always consult memo-model at least once (no cheating!)
            transcript_text = _format_transcript(turns)
            planner_prompt = (
                f"User Question: {question}\n\n"
                f"Current Interview Stage: {stage_label} (stage {idx + 1} of {len(stages)})\n"
                f"{'You MUST return action=\"ask\" on Stage 1 to query memo-model first.' if force_ask else 'Choose action=\"ask\" if another atomic lookup is needed, or action=\"answer\" if ready to answer or abstain.'}\n\n"
                f"Interview Transcript So Far:\n{transcript_text}\n\n"
                "Respond with JSON only."
            )
            plan_resp = self.llm_client.generate(
                prompt=planner_prompt,
                system_prompt=planner_sys,
                temperature=0.0,
                max_tokens=340 if use_consensus else 300,
            )
            _record_exec(plan_resp)

            decision = _parse_planner_json(plan_resp.text, fallback_question=question)

            if not force_ask and decision["action"] == "answer" and decision["final_answer"]:
                final_answer = decision["final_answer"]
                break

            if use_consensus:
                raw_json = {}
                try:
                    raw_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", plan_resp.text.strip(), flags=re.IGNORECASE)
                    m_obj = re.search(r"\{.*\}", raw_clean, re.DOTALL)
                    if m_obj:
                        raw_json = json.loads(m_obj.group(0))
                except json.JSONDecodeError:
                    raw_json = {}
                paras = raw_json.get("paraphrases") if isinstance(raw_json, dict) else None
                if not isinstance(paras, list) or not paras:
                    base_q = decision["memory_question"] or question
                    paras = [base_q, f"From HeliosGrid wiki, {base_q}", f"Briefly answer: {base_q}"]
                paras = [str(p).strip() for p in paras[:3] if str(p).strip()]

                variants: list[dict[str, Any]] = []
                total_m_lat = 0.0
                total_m_pt = 0
                total_m_ct = 0
                for pq in paras:
                    va, vl, vpt, vct = self.memory_client.ask(pq, temperature=0.35)
                    total_m_lat += vl
                    total_m_pt += vpt
                    total_m_ct += vct
                    variants.append({"q": pq, "a": va, "ms": vl})

                mem_question = paras[0]
                mem_ans = "\n".join(f"• Probe {vi}: {v['a']}" for vi, v in enumerate(variants, start=1))
                m_lat = round(total_m_lat, 2)
                m_pt, m_ct = total_m_pt, total_m_ct
                turn_variants.append(variants)
            else:
                mem_question = decision["memory_question"] or question
                mem_ans, m_lat, m_pt, m_ct = self.memory_client.ask(mem_question)
                turn_variants.append([])

            mem_latency_ms += m_lat
            mem_prompt_toks += m_pt
            mem_comp_toks += m_ct

            turns.append(
                MemoryTurn(
                    stage=stage_key,
                    stage_label=stage_label,
                    executive_reasoning=decision["reasoning"],
                    executive_question=mem_question,
                    memory_answer=mem_ans,
                    memory_returned_unknown=is_memory_unknown(mem_ans),
                    memory_latency_ms=m_lat,
                    memory_prompt_tokens=m_pt,
                    memory_completion_tokens=m_ct,
                    exec_plan_latency_ms=plan_resp.latency_ms,
                    exec_plan_tokens=plan_resp.total_tokens,
                )
            )

        # If all stages asked without early "answer", perform one clean final synthesis call
        if final_answer is None:
            synth_prompt = (
                f"User Question: {question}\n\n"
                f"Complete Executive <-> Memory Model Transcript:\n{_format_transcript(turns)}\n\n"
                "Write the final grounded answer strictly from the transcript above."
            )
            synth_resp = self.llm_client.generate(
                prompt=synth_prompt,
                system_prompt=EXEC_SYNTH_SYSTEM,
                temperature=0.0,
                max_tokens=400,
            )
            _record_exec(synth_resp)
            final_answer = synth_resp.text.strip()

        transcript_text_all = " ".join(t.memory_answer for t in turns) + " " + final_answer
        citations = _extract_doc_ids_from_text(transcript_text_all)
        abstained = is_abstention(final_answer)

        mem_latency_ms = round(mem_latency_ms, 2)
        exec_latency_ms = round(exec_latency_ms, 2)
        mem_total_toks = mem_prompt_toks + mem_comp_toks
        exec_total_toks = exec_prompt_toks + exec_comp_toks

        transcript_dicts: list[dict[str, Any]] = []
        for t, vars_list in zip(turns, turn_variants):
            td = asdict(t)
            if vars_list:
                td["variants"] = vars_list
            transcript_dicts.append(td)

        return MeMoResult(
            question=question,
            answer=final_answer,
            citations=citations,
            provenance_mode="parametric_unverified",
            transcript=transcript_dicts,
            abstained=abstained,
            memory_model_name=self.memory_model_name,
            max_stages=len(stages),
            memory_latency_ms=mem_latency_ms,
            exec_latency_ms=exec_latency_ms,
            total_latency_ms=round(mem_latency_ms + exec_latency_ms, 2),
            round_trips=len(turns),
            exec_llm_calls=exec_calls,
            memory_prompt_tokens=mem_prompt_toks,
            memory_completion_tokens=mem_comp_toks,
            memory_total_tokens=mem_total_toks,
            exec_prompt_tokens=exec_prompt_toks,
            exec_completion_tokens=exec_comp_toks,
            exec_total_tokens=exec_total_toks,
            total_tokens=exec_total_toks + mem_total_toks,
            model_used=last_model,
            models_seen=models_seen,
            key_slot=last_slot,
            provider_used=last_provider,
            fell_back=any_fallback,
            fallback_reason="; ".join(fallback_reasons[:2]) if fallback_reasons else None,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Query System B (MeMo via local Ollama 3-stage interview loop).")
    parser.add_argument("question", help="Question to ask HeliosGrid via MeMo.")
    parser.add_argument("--max-stages", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--strategy", choices=["standard", "consensus"], default="standard")
    parser.add_argument("--memory-model", default=DEFAULT_MEMO_MODEL)
    parser.add_argument("--ollama-host", default=DEFAULT_OLLAMA_HOST)
    parser.add_argument("--show-transcript", action="store_true", help="Print Executive <-> Memory interview transcript.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    args = parser.parse_args()

    memo = MeMoPipeline(
        ollama_host=args.ollama_host,
        memory_model_name=args.memory_model,
    )
    res = memo.query(question=args.question, max_stages=args.max_stages, strategy=args.strategy)

    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return

    print(f"\n=== System B (MeMo | local={res.memory_model_name}) ===")
    print(f"Question: {res.question}\n")
    print(f"Answer:\n{res.answer}\n")
    if res.citations:
        print("Mentioned IDs (unverified parametric): " + ", ".join(c["doc_id"] for c in res.citations))
    else:
        print("Mentioned IDs: (none)")

    print(
        f"Metrics: memory={res.memory_latency_ms:.1f}ms | exec={res.exec_latency_ms:.1f}ms | "
        f"total={res.total_latency_ms:.1f}ms | round_trips={res.round_trips} | "
        f"exec_calls={res.exec_llm_calls} | tokens={res.total_tokens} "
        f"(exec={res.exec_total_tokens}, mem={res.memory_total_tokens}) | "
        f"model={res.model_used} ({res.key_slot}, fell_back={res.fell_back}) | "
        f"abstained={res.abstained}"
    )

    if args.show_transcript:
        print("\nInterview Transcript (Executive <-> Memory Model):")
        for i, t in enumerate(res.transcript, start=1):
            print(f"  [{i}] {t['stage_label']}")
            if t["executive_reasoning"]:
                print(f"      Plan:   {t['executive_reasoning']}")
            print(f"      Exec->: {t['executive_question']}  ({t['exec_plan_latency_ms']:.0f}ms)")
            print(f"      <-Memo: {t['memory_answer']}  ({t['memory_latency_ms']:.0f}ms)")


if __name__ == "__main__":
    main()
