"""Day 2 unit tests: Markdown chunking, BM25 tokenizer, RRF fusion, and RAG pipeline."""

from __future__ import annotations

import unittest

from rag_pipeline.query_rag import (
    HybridRAGPipeline,
    is_abstention,
    reciprocal_rank_fusion,
)
from rag_pipeline.text_utils import (
    chunk_markdown_document,
    parse_frontmatter,
    tokenize_for_bm25,
)
from utils.llm_client import UnifiedLLMClient


class TestRAGTextUtils(unittest.TestCase):
    def test_bm25_tokenizer_preserves_identifiers_and_parts(self) -> None:
        toks = tokenize_for_bm25("INC-2025-041 impacted bill:v2: keys (PD-MERIDIAN)")
        self.assertIn("inc-2025-041", toks)
        self.assertIn("041", toks)
        self.assertIn("bill:v2", toks)
        self.assertIn("pd-meridian", toks)

    def test_frontmatter_and_section_chunking(self) -> None:
        sample = """---
id: TEST-01
title: "Sample Doc"
category: projects
owner_team: TEAM-ATLAS
last_updated: 2026-06-01
status: GA
---

# Sample Doc

## Overview
Short overview text about Hyperion.

## Key Facts
- Budget: $1.4M
- Latency: 42 ms
"""
        meta, body = parse_frontmatter(sample)
        self.assertEqual(meta["id"], "TEST-01")
        self.assertEqual(meta["title"], "Sample Doc")
        self.assertTrue(body.startswith("# Sample Doc"))

        chunks = chunk_markdown_document(sample, rel_path="projects/sample.md")
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["chunk_id"], "TEST-01::0")
        self.assertEqual(chunks[0]["section"], "Overview")
        self.assertIn("Doc: Sample Doc", chunks[0]["text"])
        self.assertEqual(chunks[1]["section"], "Key Facts")
        self.assertIn("$1.4M", chunks[1]["text"])


class TestHybridRAGLogic(unittest.TestCase):
    def test_reciprocal_rank_fusion_boosts_shared_hits(self) -> None:
        vec = [("c1", 0.90), ("c2", 0.80), ("c3", 0.70)]
        bm25 = [("c2", 12.5), ("c4", 10.0), ("c1", 5.0)]
        fused = reciprocal_rank_fusion(vec, bm25, rrf_k=60)
        # c2 (rank 2 vec + rank 1 bm25) and c1 (rank 1 vec + rank 3 bm25) should top the list
        top2 = [r["chunk_id"] for r in fused[:2]]
        self.assertEqual(top2[0], "c2")
        self.assertEqual(top2[1], "c1")
        self.assertEqual(fused[0]["vector_rank"], 2)
        self.assertEqual(fused[0]["bm25_rank"], 1)

    def test_abstention_detection(self) -> None:
        self.assertTrue(is_abstention("I cannot answer this based on the provided documents."))
        self.assertFalse(is_abstention("Priya Ramanathan leads Team Meridian [TEAM-MERIDIAN | teams/team_meridian.md]."))

    def test_pipeline_query_mocked_llm(self) -> None:
        def fake_transport(slot, prompt, **_kwargs):
            return (
                "Priya Ramanathan leads Team Meridian in Bengaluru [TEAM-MERIDIAN | teams/team_meridian.md].",
                120,
                22,
            )

        fake_client = UnifiedLLMClient(
            primary_api_key="fake-key",
            primary_model="gemini-4-hydrogen",
            _transport=fake_transport,
            _sleep=lambda _s: None,
        )
        rag = HybridRAGPipeline(collection="baseline", llm_client=fake_client)
        rag.retrieve = lambda question, top_k=5, **kw: (  # type: ignore[method-assign]
            [
                {
                    "chunk_id": "TEAM-MERIDIAN::0",
                    "doc_id": "TEAM-MERIDIAN",
                    "title": "Team Meridian",
                    "source_path": "teams/team_meridian.md",
                    "category": "teams",
                    "section": "Quick Facts",
                    "last_updated": "2026-06-18",
                    "text": "Team Lead: Priya Ramanathan. Primary Office: Bengaluru.",
                    "raw_section_text": "Team Lead: Priya Ramanathan.",
                    "vector_rank": 1,
                    "vector_score": 0.91,
                    "bm25_rank": 1,
                    "bm25_score": 8.4,
                    "rrf_score": 0.032787,
                }
            ],
            11.5,
        )

        res = rag.query("Who leads Team Meridian?", top_k=5)
        self.assertFalse(res.abstained)
        self.assertEqual(res.round_trips, 1)
        self.assertEqual(res.retrieval_latency_ms, 11.5)
        self.assertEqual(res.total_tokens, 142)
        self.assertEqual(res.model_used, "gemini-4-hydrogen")
        self.assertEqual(len(res.citations), 1)
        self.assertEqual(res.citations[0]["doc_id"], "TEAM-MERIDIAN")


if __name__ == "__main__":
    unittest.main()
