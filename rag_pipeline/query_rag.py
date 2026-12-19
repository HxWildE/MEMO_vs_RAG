#!/usr/bin/env python3
"""System A (RAG) query engine: Hybrid Search (ChromaDB + BM25 via RRF)
+ Executive LLM synthesis with exact citations and split latency/fairness logging.

Usage:
  python -m rag_pipeline.query_rag "Who leads Team Meridian?"
  python -m rag_pipeline.query_rag "Who leads the team owning the project that fixed INC-2025-041?" --top-k 6 --show-chunks
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from rag_pipeline.ingest import (
    COLLECTION_NAMES,
    DEFAULT_DB_DIR,
    DEFAULT_EMBEDDING_MODEL,
    bm25_index_path,
)
from rag_pipeline.text_utils import tokenize_for_bm25
from utils.llm_client import UnifiedLLMClient, get_llm_client

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

DEFAULT_TOP_K = int(os.getenv("RAG_TOP_K", "5"))

RAG_SYSTEM_PROMPT = """You are the Executive Assistant for HeliosGrid Systems answering questions strictly from retrieved internal wiki chunks.

Rules:
1. Use ONLY the facts explicitly stated in the retrieved context chunks below. Do NOT use outside knowledge or guess.
2. Cite every key fact inline using the exact format `[DOC-ID | source_path]` (for example: `[TEAM-MERIDIAN | teams/team_meridian.md]`).
3. For multi-hop questions, connect facts cleanly across the provided chunks and cite every document you used.
4. If the retrieved chunks do NOT contain enough information to answer the question confidently, reply starting with:
   `I cannot answer this based on the provided documents.`
   and briefly explain what specific information is missing. Never fabricate names, dates, numbers, budgets, passwords, or metrics.
5. Keep the answer concise, accurate, and direct."""

_ABSTENTION_MARKERS = (
    "i cannot answer this based on the provided documents",
    "not documented in the provided",
    "not mentioned in the provided",
    "does not contain",
    "do not contain",
    "not provided in the context",
    "no information about",
    "cannot be determined from the provided",
)


@dataclass
class RAGResult:
    """Structured output returned by System A (Hybrid RAG)."""

    question: str
    answer: str
    citations: list[dict[str, str]]
    retrieved_chunks: list[dict[str, Any]]
    abstained: bool
    collection: str
    top_k: int
    # Architectural & wall-clock metrics (split honestly)
    retrieval_latency_ms: float
    llm_latency_ms: float
    total_latency_ms: float
    round_trips: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    # Fairness metadata from UnifiedLLMClient
    model_used: str
    key_slot: str
    provider_used: str
    fell_back: bool
    fallback_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def reciprocal_rank_fusion(
    vector_ranked: list[tuple[str, float]],
    bm25_ranked: list[tuple[str, float]],
    rrf_k: int = 60,
    w_vector: float = 1.0,
    w_bm25: float = 1.0,
) -> list[dict[str, Any]]:
    """Fuse dense vector rankings and sparse BM25 rankings using RRF.

    Formula: score(c) = w_vec / (k + rank_vec) + w_bm25 / (k + rank_bm25)
    """
    fused: dict[str, dict[str, Any]] = {}

    for rank, (chunk_id, score) in enumerate(vector_ranked, start=1):
        entry = fused.setdefault(
            chunk_id,
            {
                "chunk_id": chunk_id,
                "vector_rank": None,
                "vector_score": 0.0,
                "bm25_rank": None,
                "bm25_score": 0.0,
                "rrf_score": 0.0,
            },
        )
        entry["vector_rank"] = rank
        entry["vector_score"] = round(float(score), 4)
        entry["rrf_score"] += w_vector / (rrf_k + rank)

    for rank, (chunk_id, score) in enumerate(bm25_ranked, start=1):
        entry = fused.setdefault(
            chunk_id,
            {
                "chunk_id": chunk_id,
                "vector_rank": None,
                "vector_score": 0.0,
                "bm25_rank": None,
                "bm25_score": 0.0,
                "rrf_score": 0.0,
            },
        )
        entry["bm25_rank"] = rank
        entry["bm25_score"] = round(float(score), 4)
        entry["rrf_score"] += w_bm25 / (rrf_k + rank)

    results = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
    for item in results:
        item["rrf_score"] = round(item["rrf_score"], 6)
    return results


def is_abstention(answer: str) -> bool:
    lowered = answer.strip().lower()
    return any(marker in lowered for marker in _ABSTENTION_MARKERS)


def format_context_block(chunks: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        blocks.append(
            f"--- CHUNK {idx} | [{ch['doc_id']} | {ch['source_path']}] "
            f"(rrf={ch['rrf_score']:.4f}, vec={ch['vector_score']:.3f}, bm25={ch['bm25_score']:.2f}) ---\n"
            f"{ch['text']}"
        )
    return "\n\n".join(blocks)


def _extract_citations(answer: str, chunks: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Return unique cited documents present in the retrieved context."""
    seen: set[str] = set()
    citations: list[dict[str, str]] = []
    for ch in chunks:
        key = ch["source_path"]
        if key in seen:
            continue
        if ch["doc_id"] in answer or ch["source_path"] in answer:
            seen.add(key)
            citations.append(
                {
                    "doc_id": ch["doc_id"],
                    "source_path": ch["source_path"],
                    "title": ch["title"],
                    "section": ch["section"],
                }
            )
    return citations


class HybridRAGPipeline:
    """Warm, reusable Hybrid Search (ChromaDB + BM25) RAG pipeline."""

    def __init__(
        self,
        collection: str = "baseline",
        db_dir: str | Path = DEFAULT_DB_DIR,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        llm_client: Optional[UnifiedLLMClient] = None,
    ) -> None:
        if collection not in COLLECTION_NAMES:
            raise ValueError(f"Unknown collection {collection!r}; choose 'baseline' or 'updated'.")
        self.collection = collection
        self.db_dir = Path(db_dir)
        self.embedding_model = embedding_model
        self.llm_client = llm_client or get_llm_client()

        self._chroma_col = None
        self._bm25 = None
        self._chunk_ids: list[str] = []
        self._chunks_by_id: dict[str, dict[str, Any]] = {}

    def _ensure_loaded(self) -> None:
        if self._chroma_col is not None and self._bm25 is not None:
            return

        bm25_file = bm25_index_path(self.db_dir, self.collection)
        if not bm25_file.exists():
            raise FileNotFoundError(
                f"BM25 index not found at {bm25_file}. "
                f"Run `python -m rag_pipeline.ingest --collection {self.collection}` first."
            )

        payload = json.loads(bm25_file.read_text(encoding="utf-8"))
        chunks = payload["chunks"]
        from rank_bm25 import BM25Okapi

        self._chunk_ids = [c["chunk_id"] for c in chunks]
        self._chunks_by_id = {c["chunk_id"]: c for c in chunks}
        self._bm25 = BM25Okapi([c["tokens"] for c in chunks])

        import chromadb
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

        embed_fn = SentenceTransformerEmbeddingFunction(model_name=self.embedding_model)
        chroma_client = chromadb.PersistentClient(path=str(self.db_dir))
        self._chroma_col = chroma_client.get_collection(
            name=COLLECTION_NAMES[self.collection],
            embedding_function=embed_fn,
        )

    def retrieve(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        rrf_k: int = 60,
        w_vector: float = 1.0,
        w_bm25: float = 1.0,
    ) -> tuple[list[dict[str, Any]], float]:
        """Run hybrid ChromaDB + BM25 search with RRF fusion."""
        self._ensure_loaded()
        start = time.perf_counter()

        total_chunks = len(self._chunk_ids)
        candidate_k = min(max(top_k * 3, 15), total_chunks)

        # 1. Dense vector search (ChromaDB cosine distance -> similarity = 1 - dist)
        vec_resp = self._chroma_col.query(
            query_texts=[question],
            n_results=candidate_k,
            include=["distances"],
        )
        vec_ids = vec_resp["ids"][0]
        vec_dists = vec_resp["distances"][0]
        vector_ranked = [(cid, max(0.0, 1.0 - float(dist))) for cid, dist in zip(vec_ids, vec_dists)]

        # 2. Sparse lexical search (BM25Okapi)
        q_tokens = tokenize_for_bm25(question)
        bm25_scores = self._bm25.get_scores(q_tokens) if q_tokens else [0.0] * total_chunks
        scored_bm25 = sorted(
            zip(self._chunk_ids, bm25_scores),
            key=lambda x: x[1],
            reverse=True,
        )[:candidate_k]
        bm25_ranked = [(cid, float(score)) for cid, score in scored_bm25 if score > 0]

        # 3. Reciprocal Rank Fusion
        fused = reciprocal_rank_fusion(
            vector_ranked=vector_ranked,
            bm25_ranked=bm25_ranked,
            rrf_k=rrf_k,
            w_vector=w_vector,
            w_bm25=w_bm25,
        )[:top_k]

        retrieved: list[dict[str, Any]] = []
        for entry in fused:
            chunk = self._chunks_by_id[entry["chunk_id"]]
            retrieved.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "title": chunk["title"],
                    "source_path": chunk["source_path"],
                    "category": chunk["category"],
                    "section": chunk["section"],
                    "last_updated": chunk["last_updated"],
                    "text": chunk["text"],
                    "raw_section_text": chunk.get("raw_section_text", chunk["text"]),
                    "vector_rank": entry["vector_rank"],
                    "vector_score": entry["vector_score"],
                    "bm25_rank": entry["bm25_rank"],
                    "bm25_score": entry["bm25_score"],
                    "rrf_score": entry["rrf_score"],
                }
            )

        retrieval_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return retrieved, retrieval_ms

    def query(self, question: str, top_k: int = DEFAULT_TOP_K) -> RAGResult:
        """Execute full hybrid retrieval + Executive LLM synthesis."""
        chunks, retrieval_ms = self.retrieve(question=question, top_k=top_k)
        context_block = format_context_block(chunks)

        user_prompt = (
            f"Retrieved Context Chunks:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer strictly using the retrieved context chunks above with inline citations."
        )
        llm_resp = self.llm_client.generate(
            prompt=user_prompt,
            system_prompt=RAG_SYSTEM_PROMPT,
            temperature=0.0,
        )

        answer = llm_resp.text.strip()
        citations = _extract_citations(answer, chunks)
        abstained = is_abstention(answer)

        return RAGResult(
            question=question,
            answer=answer,
            citations=citations,
            retrieved_chunks=chunks,
            abstained=abstained,
            collection=self.collection,
            top_k=top_k,
            retrieval_latency_ms=retrieval_ms,
            llm_latency_ms=llm_resp.latency_ms,
            total_latency_ms=round(retrieval_ms + llm_resp.latency_ms, 2),
            round_trips=1,
            prompt_tokens=llm_resp.prompt_tokens,
            completion_tokens=llm_resp.completion_tokens,
            total_tokens=llm_resp.total_tokens,
            model_used=llm_resp.model_used,
            key_slot=llm_resp.key_slot,
            provider_used=llm_resp.provider_used,
            fell_back=llm_resp.fell_back,
            fallback_reason=llm_resp.fallback_reason,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Query System A (Hybrid ChromaDB + BM25 RAG).")
    parser.add_argument("question", help="Question to ask HeliosGrid wiki via RAG.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of fused chunks to retrieve.")
    parser.add_argument("--collection", choices=["baseline", "updated"], default="baseline")
    parser.add_argument("--db-dir", default=DEFAULT_DB_DIR)
    parser.add_argument("--show-chunks", action="store_true", help="Print retrieved chunk scores & paths.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    args = parser.parse_args()

    rag = HybridRAGPipeline(collection=args.collection, db_dir=args.db_dir)
    result = rag.query(question=args.question, top_k=args.top_k)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return

    print(f"\n=== System A (Hybrid RAG | {result.collection}) ===")
    print(f"Question: {result.question}\n")
    print(f"Answer:\n{result.answer}\n")
    if result.citations:
        cite_str = ", ".join(f"{c['doc_id']} ({c['source_path']})" for c in result.citations)
        print(f"Citations: {cite_str}")
    else:
        print("Citations: (none cited)")

    print(
        f"Metrics: retrieval={result.retrieval_latency_ms:.1f}ms | "
        f"llm={result.llm_latency_ms:.1f}ms | total={result.total_latency_ms:.1f}ms | "
        f"round_trips={result.round_trips} | tokens={result.total_tokens} | "
        f"model={result.model_used} ({result.key_slot}, fell_back={result.fell_back}) | "
        f"abstained={result.abstained}"
    )

    if args.show_chunks:
        print("\nRetrieved Chunks:")
        for i, ch in enumerate(result.retrieved_chunks, start=1):
            print(
                f"  {i}. [{ch['doc_id']} | {ch['source_path']} :: {ch['section']}] "
                f"rrf={ch['rrf_score']:.4f} vec={ch['vector_score']:.3f}(#{ch['vector_rank']}) "
                f"bm25={ch['bm25_score']:.2f}(#{ch['bm25_rank']})"
            )


if __name__ == "__main__":
    main()
