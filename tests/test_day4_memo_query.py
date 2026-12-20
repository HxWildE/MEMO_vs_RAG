"""Day 4 unit tests: MeMo 3-stage interview loop, split metrics, abstention, and parsing."""

from __future__ import annotations

import json
import unittest

from memo_pipeline.query_memo import (
    MeMoPipeline,
    _parse_planner_json,
    is_abstention,
    is_memory_unknown,
)
from utils.llm_client import UnifiedLLMClient


class _FakeMemoryClient:
    def __init__(self, answers: list[str], model: str = "memo-model") -> None:
        self.answers = list(answers)
        self.model = model
        self.asked: list[str] = []

    def ask(self, question: str) -> tuple[str, float, int, int]:
        self.asked.append(question)
        ans = self.answers.pop(0) if self.answers else "UNKNOWN: I do not have that information in my memory."
        return ans, 250.0, 90, 25


class TestDay4MeMoQuery(unittest.TestCase):
    def test_unknown_and_abstention_helpers(self) -> None:
        self.assertTrue(is_memory_unknown("UNKNOWN: I do not have that information in my memory."))
        self.assertFalse(is_memory_unknown("PD-SENTINEL (TEAM-SENTINEL)"))
        self.assertTrue(is_abstention("I cannot answer this based on the memory model."))
        self.assertFalse(is_abstention("Mateo Delgado in Madrid (TEAM-SOLSTICE)."))

    def test_parse_planner_json_with_fences_and_garbage(self) -> None:
        raw = '```json\n{"action":"ask","reasoning":"Need owner","memory_question":"Who owns Project Vega?"}\n```'
        parsed = _parse_planner_json(raw, "fallback q")
        self.assertEqual(parsed["action"], "ask")
        self.assertEqual(parsed["memory_question"], "Who owns Project Vega?")

        bad = "not json at all"
        parsed_bad = _parse_planner_json(bad, "fallback q")
        self.assertEqual(parsed_bad["action"], "ask")
        self.assertEqual(parsed_bad["memory_question"], "fallback q")

    def test_three_stage_loop_and_split_metrics(self) -> None:
        exec_replies = [
            json.dumps({
                "action": "ask",
                "reasoning": "Stage 1 grounding on INC-2025-041",
                "memory_question": "Which project remediated INC-2025-041?",
            }),
            json.dumps({
                "action": "ask",
                "reasoning": "Stage 2 entity ID for Project Vega owner",
                "memory_question": "Which team owns Project Vega?",
            }),
            json.dumps({
                "action": "ask",
                "reasoning": "Stage 3 answer seeking for Team Solstice lead & office",
                "memory_question": "Who leads Team Solstice and where is their office?",
            }),
            "INC-2025-041 was remediated by Project Vega (PROJ-VEGA), owned by Team Solstice (TEAM-SOLSTICE), led by Mateo Delgado in Madrid.",
        ]
        idx = {"i": 0}

        def fake_transport(slot, prompt, **_kwargs):
            text = exec_replies[idx["i"]]
            idx["i"] += 1
            return text, 100, 30

        fake_exec = UnifiedLLMClient(
            primary_api_key="fake",
            primary_model="gemini-3.5-flash-lite",
            _transport=fake_transport,
            _sleep=lambda _s: None,
        )
        fake_mem = _FakeMemoryClient([
            "Project Vega (PROJ-VEGA) remediated INC-2025-041.",
            "Team Solstice (TEAM-SOLSTICE) owns Project Vega.",
            "Mateo Delgado leads Team Solstice in Madrid (TEAM-SOLSTICE).",
        ])

        pipe = MeMoPipeline(memory_client=fake_mem, llm_client=fake_exec)
        res = pipe.query("Who leads the team owning the project that remediated INC-2025-041?")

        self.assertEqual(res.round_trips, 3)
        self.assertEqual(res.exec_llm_calls, 4)  # 3 planning calls + 1 synthesis call
        self.assertEqual(res.memory_latency_ms, 750.0)
        self.assertEqual(res.memory_total_tokens, 345)
        self.assertEqual(res.exec_total_tokens, 520)
        self.assertEqual(res.total_tokens, 865)
        self.assertEqual(res.provenance_mode, "parametric_unverified")
        self.assertFalse(res.abstained)
        self.assertIn("Mateo Delgado", res.answer)
        self.assertIn("PROJ-VEGA", [c["doc_id"] for c in res.citations])
        self.assertIn("TEAM-SOLSTICE", [c["doc_id"] for c in res.citations])

    def test_early_stop_on_unknown_abstention(self) -> None:
        exec_replies = [
            json.dumps({
                "action": "ask",
                "reasoning": "Probe salary fact",
                "memory_question": "What is Nadia Okafor's annual salary?",
            }),
            json.dumps({
                "action": "answer",
                "reasoning": "Memory model returned UNKNOWN",
                "final_answer": "I cannot answer this based on the memory model.",
            }),
        ]
        idx = {"i": 0}

        def fake_transport(slot, prompt, **_kwargs):
            text = exec_replies[idx["i"]]
            idx["i"] += 1
            return text, 80, 20

        fake_exec = UnifiedLLMClient(
            primary_api_key="fake",
            primary_model="gemini-3.5-flash-lite",
            _transport=fake_transport,
            _sleep=lambda _s: None,
        )
        fake_mem = _FakeMemoryClient(["UNKNOWN: I do not have that information in my memory."])

        pipe = MeMoPipeline(memory_client=fake_mem, llm_client=fake_exec)
        res = pipe.query("What is Nadia Okafor's annual salary?")

        self.assertEqual(res.round_trips, 1)
        self.assertEqual(res.exec_llm_calls, 2)
        self.assertTrue(res.abstained)
        self.assertTrue(res.transcript[0]["memory_returned_unknown"])


if __name__ == "__main__":
    unittest.main()
