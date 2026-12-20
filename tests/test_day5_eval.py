"""Day 5 unit tests: EM/F1, judge JSON parsing, 4-dimension aggregation, and eval checkpointing."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.metrics import (
    aggregate_system_metrics,
    exact_match,
    parse_judge_json,
    token_f1,
)
from evaluation.run_eval import run_evaluation
from memo_pipeline.query_memo import MeMoResult
from rag_pipeline.query_rag import RAGResult
from utils.llm_client import UnifiedLLMClient


class _FakeRAG:
    def __init__(self, collection: str) -> None:
        self.collection = collection

    def query(self, question: str, top_k: int = 5) -> RAGResult:
        return RAGResult(
            question=question,
            answer="Priya Ramanathan in Bengaluru [TEAM-MERIDIAN | teams/team_meridian.md]",
            citations=[{"doc_id": "TEAM-MERIDIAN", "source_path": "teams/team_meridian.md", "title": "Team Meridian", "section": "Quick Facts"}],
            retrieved_chunks=[{
                "doc_id": "TEAM-MERIDIAN",
                "source_path": "teams/team_meridian.md",
                "rrf_score": 0.032,
                "vector_score": 0.9,
                "bm25_score": 9.0,
                "text": "Team Lead: Priya Ramanathan. Primary Office: Bengaluru.",
            }],
            abstained=False,
            collection=self.collection,
            top_k=top_k,
            retrieval_latency_ms=42.0,
            llm_latency_ms=500.0,
            total_latency_ms=542.0,
            round_trips=1,
            prompt_tokens=200,
            completion_tokens=20,
            total_tokens=220,
            model_used="gemini-3.5-flash-lite",
            key_slot="primary",
            provider_used="gemini",
            fell_back=False,
        )


class _FakeMeMo:
    def query(self, question: str, max_stages: int = 3) -> MeMoResult:
        return MeMoResult(
            question=question,
            answer="Priya Ramanathan (TEAM-MERIDIAN)",
            citations=[{"doc_id": "TEAM-MERIDIAN", "source_path": "(parametric — no file pointer)", "provenance": "parametric_unverified"}],
            provenance_mode="parametric_unverified",
            transcript=[{
                "stage": "grounding",
                "stage_label": "Stage 1: Grounding",
                "executive_question": question,
                "memory_answer": "Priya Ramanathan (TEAM-MERIDIAN)",
            }],
            abstained=False,
            memory_model_name="memo-model",
            max_stages=max_stages,
            memory_latency_ms=1200.0,
            exec_latency_ms=900.0,
            total_latency_ms=2100.0,
            round_trips=2,
            exec_llm_calls=3,
            memory_prompt_tokens=80,
            memory_completion_tokens=20,
            memory_total_tokens=100,
            exec_prompt_tokens=300,
            exec_completion_tokens=40,
            exec_total_tokens=340,
            total_tokens=440,
            model_used="gemini-3.5-flash-lite",
            models_seen=["gemini-3.5-flash-lite"],
            key_slot="primary",
            provider_used="gemini",
            fell_back=False,
        )


class TestDay5Eval(unittest.TestCase):
    def test_exact_match_and_f1(self) -> None:
        self.assertEqual(exact_match("The PD-SENTINEL!", "pd-sentinel"), 1.0)
        f1 = token_f1("Priya Ramanathan Bengaluru", "Priya Ramanathan is in Bengaluru office")
        self.assertGreater(f1, 0.5)
        self.assertEqual(token_f1("totally wrong", "PD-SENTINEL"), 0.0)

    def test_parse_judge_json_clamps_and_strips_fences(self) -> None:
        parsed = parse_judge_json('```json\n{"score": 1.0, "verdict": "correct"}\n```', {"score": 0.0})
        self.assertEqual(parsed["score"], 1.0)
        self.assertEqual(parsed["verdict"], "correct")

        bad = parse_judge_json("garbage", {"score": 0.0, "verdict": "incorrect"})
        self.assertEqual(bad["score"], 0.0)
        self.assertEqual(bad["verdict"], "incorrect")

    def test_aggregate_metrics_4_dimensions(self) -> None:
        sample = [
            {
                "q_type": "single_hop", "accuracy_score": 1.0, "token_f1": 0.8, "exact_match": 0.0,
                "faithfulness_score": 1.0, "abstained": False, "citation_count": 1,
                "has_verifiable_file_provenance": True, "source_doc_recall": 1.0,
                "lookup_latency_ms": 50.0, "exec_latency_ms": 400.0, "total_latency_ms": 450.0,
                "round_trips": 1, "exec_llm_calls": 1, "exec_total_tokens": 300,
                "memory_total_tokens": 0, "total_tokens": 300, "models_seen": ["m1"], "fell_back": False,
            },
            {
                "q_type": "unanswerable", "accuracy_score": 1.0, "token_f1": 0.0, "exact_match": 0.0,
                "faithfulness_score": 1.0, "abstained": True, "citation_count": 0,
                "has_verifiable_file_provenance": True, "source_doc_recall": None,
                "lookup_latency_ms": 40.0, "exec_latency_ms": 300.0, "total_latency_ms": 340.0,
                "round_trips": 1, "exec_llm_calls": 1, "exec_total_tokens": 250,
                "memory_total_tokens": 0, "total_tokens": 250, "models_seen": ["m1"], "fell_back": True,
            },
            {
                "q_type": "updated_fact", "accuracy_score": 0.0, "matches_updated": False, "matches_old_stale": True,
                "faithfulness_score": 1.0, "abstained": False, "citation_count": 1,
                "has_verifiable_file_provenance": True, "source_doc_recall": 1.0,
                "lookup_latency_ms": 60.0, "exec_latency_ms": 500.0, "total_latency_ms": 560.0,
                "round_trips": 1, "exec_llm_calls": 1, "exec_total_tokens": 350,
                "memory_total_tokens": 0, "total_tokens": 350, "models_seen": ["m1"], "fell_back": False,
            },
        ]
        agg = aggregate_system_metrics("rag", sample)
        self.assertEqual(agg["dimension_1_accuracy_reasoning"]["single_hop_accuracy_pct"], 100.0)
        self.assertEqual(agg["dimension_2_trust_grounding"]["unanswerable_hallucination_pct"], 0.0)
        self.assertEqual(agg["dimension_3_maintenance_freshness"]["stale_old_answer_rate_pct"], 100.0)
        self.assertEqual(agg["dimension_4_systems_engineering"]["architectural"]["mean_round_trips"], 1.0)
        self.assertEqual(agg["fairness_audit"]["fallback_questions"], 1)

    def test_run_evaluation_checkpointing_and_outputs(self) -> None:
        calls = {"n": 0}

        def fake_transport(slot, prompt, **_kwargs):
            calls["n"] += 1
            return json.dumps({"score": 1.0, "verdict": "correct", "rationale": "ok"}), 50, 20

        fake_judge = UnifiedLLMClient(
            primary_api_key="fake",
            primary_model="gemini-3.5-flash-lite",
            _transport=fake_transport,
            _sleep=lambda _s: None,
        )

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ckpt = t / "ckpt.jsonl"
            s_out = t / "summary.json"
            d_out = t / "detailed.json"

            summary = run_evaluation(
                limit=2,
                resume=True,
                checkpoint_path=ckpt,
                summary_out=s_out,
                detailed_out=d_out,
                rag_baseline=_FakeRAG("baseline"),  # type: ignore[arg-type]
                rag_updated=_FakeRAG("updated"),    # type: ignore[arg-type]
                memo_pipeline=_FakeMeMo(),          # type: ignore[arg-type]
                judge_client=fake_judge,
                delay_seconds=0.0,
            )
            self.assertTrue(s_out.exists())
            self.assertTrue(d_out.exists())
            self.assertEqual(summary["rag"]["question_counts"]["total"], 2)
            self.assertEqual(summary["memo"]["question_counts"]["total"], 2)
            self.assertEqual(calls["n"], 8)  # 2 Qs * 2 systems * 2 judges

            # Resume should make 0 new judge calls!
            run_evaluation(
                limit=2,
                resume=True,
                checkpoint_path=ckpt,
                summary_out=s_out,
                detailed_out=d_out,
                rag_baseline=_FakeRAG("baseline"),  # type: ignore[arg-type]
                rag_updated=_FakeRAG("updated"),    # type: ignore[arg-type]
                memo_pipeline=_FakeMeMo(),          # type: ignore[arg-type]
                judge_client=fake_judge,
                delay_seconds=0.0,
            )
            self.assertEqual(calls["n"], 8)


if __name__ == "__main__":
    unittest.main()
