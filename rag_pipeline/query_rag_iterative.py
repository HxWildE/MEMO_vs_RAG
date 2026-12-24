#!/usr/bin/env python3
"""Iterative Multi-Hop Hybrid RAG (same 3-stage loop budget as MeMo!).

Gives RAG an apples-to-apples multi-turn budget:
  Stage 1 (Grounding)      -> Hybrid search (ChromaDB + BM25 RRF) on core entity
  Stage 2 (Entity ID)      -> Search again using intermediate entity read verbatim
  Stage 3 (Answer Seeking) -> Final search for remaining attributes + synthesis

Every single claim remains backed by verifiable retrieved file chunks & citations!

Usage:
  python -m rag_pipeline.query_rag_iterative "Who leads the team owning the project that remediated INC-2025-041?" --show-trace
  python -m rag_pipeline.query_rag_iterative "..." --collection noisy --top-k 5
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from rag_pipeline.ingest import DEFAULT_DB_DIR, DEFAULT_EMBEDDING_MODEL
from rag_pipeline.query_rag import (
    DEFAULT_TOP_K,
    RAG_SYSTEM_PROMPT,
    HybridRAGPipeline,
    _extract_citations,
    format_context_block,
    is_abstention,
)
from utils.llm_client import UnifiedLLMClient, get_llm_client

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

ITER_STAGE_LABELS = [
    ("grounding", "Stage 1: Grounding Search"),
    ("entity_id", "Stage 2: Entity ID Search"),
    ("answer_seeking", "Stage 3: Answer Seeking Search"),
]

ITER_PLANNER_SYSTEM = """You are the Executive LLM for HeliosGrid Systems solving a question via ITERATIVE Hybrid Search (ChromaDB + BM25) over internal wiki documents.

You can run up to 3 targeted searches across the wiki.
Rules:
- Stage 1: Search for the main incident, project, team, or policy ID mentioned in the question.
- Stage 2/3: Read the retrieved chunks carefully! If they mention a bridging entity (e.g., "Project Vega", "Team Solstice", "VaultToken-v4", "POL-INC-01") whose details you don't yet have, emit `action="search"` with a short, sharp keyword query naming that entity.
- Treat archived/deprecated/draft/mirror distractor docs carefully — prefer official `active`/`GA`/`production` docs without `ARCHIVE`/`DRAFT`/`LEGACY`/`SANDBOX` noise IDs!
- Never guess or invent facts not present in the retrieved chunks.

Return ONLY valid JSON (no markdown fences):
- Need another search:
  {"action": "search", "reasoning": "brief 1-sentence reason", "search_query": "short targeted search query"}
- Ready to answer (or abstain):
  {"action": "answer", "reasoning": "brief 1-sentence reason", "final_answer": "concise cited answer using [DOC-ID | source_path]"}

If abstaining, start `final_answer` with:
`I cannot answer this based on the provided documents.`"""


@dataclass
class IterativeRAGResult:
    """Structured output for Iterative Multi-Hop Hybrid RAG."""

    question: str
    answer: str
    citations: list[dict[str, str]]
    retrieved_chunks: list[dict[str, Any]]
    search_trace: list[dict[str, Any]]
    abstained: bool
    collection: str
    top_k: int
    max_stages: int
    retrieval_latency_ms: float
    llm_latency_ms: float
    total_latency_ms: float
    round_trips: int
    exec_llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model_used: str
    models_seen: list[str]
    key_slot: str
    provider_used: str
    fell_back: bool
    fallback_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_iter_json(raw_text: str, fallback_query: str) -> dict[str, str]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not m:
            return {"action": "search", "reasoning": "fallback", "search_query": fallback_query, "final_answer": ""}
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return {"action": "search", "reasoning": "fallback", "search_query": fallback_query, "final_answer": ""}
    if not isinstance(data, dict):
        return {"action": "search", "reasoning": "fallback", "search_query": fallback_query, "final_answer": ""}
    return {
        "action": str(data.get("action", "search")).strip().lower(),
        "reasoning": str(data.get("reasoning", "")).strip(),
        "search_query": str(data.get("search_query", "")).strip(),
        "final_answer": str(data.get("final_answer", "")).strip(),
    }


class IterativeRAGPipeline:
    """Multi-turn Hybrid RAG giving RAG the same 3-stage loop budget as MeMo."""

    def __init__(
        self,
        collection: str = "baseline",
        db_dir: str | Path = DEFAULT_DB_DIR,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        llm_client: Optional[UnifiedLLMClient] = None,
        base_rag: Optional[HybridRAGPipeline] = None,
    ) -> None:
        self.collection = collection
        self.llm_client = llm_client or get_llm_client()
        self.base_rag = base_rag or HybridRAGPipeline(
            collection=collection,
            db_dir=db_dir,
            embedding_model=embedding_model,
            llm_client=self.llm_client,
        )

    def query(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        max_stages: int = 3,
    ) -> IterativeRAGResult:
        stages = ITER_STAGE_LABELS[: max(1, min(max_stages, len(ITER_STAGE_LABELS)))]
        collected_chunks: list[dict[str, Any]] = []
        seen_chunk_ids: set[str] = set()
        search_trace: list[dict[str, Any]] = []

        ret_ms_total = 0.0
        llm_ms_total = 0.0
        prompt_toks = 0
        comp_toks = 0
        exec_calls = 0
        models_seen: list[str] = []
        last_model = ""
        last_slot = ""
        last_provider = ""
        any_fallback = False
        fallback_reasons: list[str] = []
        final_answer: Optional[str] = None

        def _record(resp) -> None:
            nonlocal llm_ms_total, prompt_toks, comp_toks, exec_calls
            nonlocal last_model, last_slot, last_provider, any_fallback
            exec_calls += 1
            llm_ms_total += resp.latency_ms
            prompt_toks += resp.prompt_tokens
            comp_toks += resp.completion_tokens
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
            force_search = idx == 0
            context_block = format_context_block(collected_chunks[-12:]) if collected_chunks else "(No chunks retrieved yet.)"
            planner_prompt = (
                f"User Question: {question}\n\n"
                f"Current Step: {stage_label} ({idx + 1}/{len(stages)})\n"
                f"{'You MUST return action=\"search\" first.' if force_search else 'Return action=\"search\" for a missing bridge entity, or action=\"answer\" if ready.'}\n\n"
                f"Retrieved Chunks So Far ({len(collected_chunks)} unique):\n{context_block}\n\n"
                "JSON only."
            )
            plan_resp = self.llm_client.generate(
                prompt=planner_prompt,
                system_prompt=ITER_PLANNER_SYSTEM,
                temperature=0.0,
                max_tokens=360,
            )
            _record(plan_resp)
            dec = _parse_iter_json(plan_resp.text, fallback_query=question)

            if not force_search and dec["action"] == "answer" and dec["final_answer"]:
                final_answer = dec["final_answer"]
                break

            sq = dec["search_query"] or question
            chunks, r_ms = self.base_rag.retrieve(question=sq, top_k=top_k)
            ret_ms_total += r_ms
            new_hits = 0
            for ch in chunks:
                if ch["chunk_id"] not in seen_chunk_ids:
                    seen_chunk_ids.add(ch["chunk_id"])
                    collected_chunks.append(ch)
                    new_hits += 1

            search_trace.append(
                {
                    "stage": stage_key,
                    "stage_label": stage_label,
                    "reasoning": dec["reasoning"],
                    "search_query": sq,
                    "retrieval_latency_ms": r_ms,
                    "new_chunks_added": new_hits,
                    "doc_ids_returned": [c["doc_id"] for c in chunks],
                }
            )

        if final_answer is None:
            context_block = format_context_block(collected_chunks)
            synth_prompt = (
                f"Retrieved Context Chunks ({len(collected_chunks)} unique across {len(search_trace)} search turn(s)):\n"
                f"{context_block}\n\n"
                f"Question: {question}\n\n"
                "Answer strictly from the official retrieved chunks above with inline `[DOC-ID | source_path]` citations."
            )
            synth_resp = self.llm_client.generate(
                prompt=synth_prompt,
                system_prompt=RAG_SYSTEM_PROMPT,
                temperature=0.0,
                max_tokens=450,
            )
            _record(synth_resp)
            final_answer = synth_resp.text.strip()

        citations = _extract_citations(final_answer, collected_chunks)
        ret_ms_total = round(ret_ms_total, 2)
        llm_ms_total = round(llm_ms_total, 2)

        return IterativeRAGResult(
            question=question,
            answer=final_answer,
            citations=citations,
            retrieved_chunks=collected_chunks,
            search_trace=search_trace,
            abstained=is_abstention(final_answer),
            collection=self.collection,
            top_k=top_k,
            max_stages=len(stages),
            retrieval_latency_ms=ret_ms_total,
            llm_latency_ms=llm_ms_total,
            total_latency_ms=round(ret_ms_total + llm_ms_total, 2),
            round_trips=len(search_trace),
            exec_llm_calls=exec_calls,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            total_tokens=prompt_toks + comp_toks,
            model_used=last_model,
            models_seen=models_seen,
            key_slot=last_slot,
            provider_used=last_provider,
            fell_back=any_fallback,
            fallback_reason="; ".join(fallback_reasons[:2]) if fallback_reasons else None,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Query Iterative Multi-Hop Hybrid RAG.")
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--max-stages", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--collection", choices=["baseline", "updated", "noisy"], default="baseline")
    parser.add_argument("--show-trace", action="store_true")
    args = parser.parse_args()

    pipe = IterativeRAGPipeline(collection=args.collection)
    r = pipe.query(args.question, top_k=args.top_k, max_stages=args.max_stages)
    print(f"\n=== Iterative RAG ({r.collection}, rt={r.round_trips}, exec={r.exec_llm_calls}) ===")
    print(f"A: {r.answer}\n")
    print(f"Metrics: ret={r.retrieval_latency_ms:.0f}ms llm={r.llm_latency_ms:.0f}ms total={r.total_latency_ms:.0f}ms toks={r.total_tokens} abstained={r.abstained}")
    if args.show_trace:
        for i, st in enumerate(r.search_trace, start=1):
            print(f"  [{i}] {st['stage_label']}: '{st['search_query']}' -> {st['doc_ids_returned']} (+{st['new_chunks_added']} new)")


if __name__ == "__main__":
    main()
