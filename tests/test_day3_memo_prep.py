"""Day 3 unit tests: reflection generator logic, checkpointing, zero leakage, and notebook."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from memo_pipeline.constants import MEMORY_MODEL_SYSTEM_PROMPT
from memo_pipeline.generate_reflections import (
    generate_reflections,
    load_raw_documents,
    normalize_question,
    parse_qa_json,
    select_linked_pairs,
)
from utils.llm_client import UnifiedLLMClient

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "memo_pipeline" / "train_memory_model.ipynb"


class TestDay3Reflections(unittest.TestCase):
    def test_load_raw_docs_and_select_pairs(self) -> None:
        docs = load_raw_documents()
        self.assertEqual(len(docs), 38)
        pairs = select_linked_pairs(docs, max_pairs=50)
        self.assertEqual(len(pairs), 50)
        # Every pair must contain distinct, existing docs with zero duplicates
        seen = set()
        for a, b in pairs:
            self.assertNotEqual(a, b)
            self.assertIn(a, docs)
            self.assertIn(b, docs)
            key = tuple(sorted((a, b)))
            self.assertNotIn(key, seen)
            seen.add(key)

    def test_parse_qa_json_handles_fences_and_noise(self) -> None:
        raw = """Here you go:
```json
[
  {"question": "Who leads Team Meridian?", "answer": "Priya Ramanathan (TEAM-MERIDIAN).", "kind": "direct"},
  {"question": "Which team does Priya Ramanathan lead?", "answer": "Team Meridian (TEAM-MERIDIAN).", "kind": "reverse"},
  {"question": "Bad?", "answer": "x", "kind": "direct"}
]
```
Done!"""
        items = parse_qa_json(raw)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["kind"], "direct")
        self.assertEqual(items[1]["kind"], "reverse")

    def test_checkpoint_resume_and_dedup(self) -> None:
        calls = {"n": 0}

        def fake_transport(slot, prompt, **_kwargs):
            calls["n"] += 1
            payload = [
                {
                    "question": f"What is HeliosGrid test fact number {calls['n']}?",
                    "answer": f"Fact {calls['n']}",
                    "kind": "direct",
                },
                {
                    "question": "Duplicate shared question about HeliosGrid?",
                    "answer": "Shared answer",
                    "kind": "reverse",
                },
            ]
            return (json.dumps(payload), 80, 40)

        fake_client = UnifiedLLMClient(
            primary_api_key="fake",
            primary_model="gemini-3.5-flash-lite",
            _transport=fake_transport,
            _sleep=lambda _s: None,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out = tmp_path / "reflections_qa.jsonl"
            ckpt = tmp_path / "ckpt.jsonl"
            stats_p = tmp_path / "stats.json"

            s1 = generate_reflections(
                output_path=out,
                checkpoint_path=ckpt,
                stats_path=stats_p,
                llm_client=fake_client,
                max_docs=2,
                skip_pairs=True,
                delay_seconds=0.0,
                resume=True,
            )
            self.assertEqual(s1["api_calls_this_run"], 2)
            # 2 unique + 1 deduped shared question = 3
            self.assertEqual(s1["final_unique_qa_pairs"], 3)

            # Re-run with resume=True -> 0 new API calls!
            s2 = generate_reflections(
                output_path=out,
                checkpoint_path=ckpt,
                stats_path=stats_p,
                llm_client=fake_client,
                max_docs=2,
                skip_pairs=True,
                delay_seconds=0.0,
                resume=True,
            )
            self.assertEqual(s2["api_calls_this_run"], 0)
            self.assertEqual(s2["final_unique_qa_pairs"], 3)

            # Verify ChatML format uses exact shared system prompt
            first = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(first["messages"][0]["role"], "system")
            self.assertEqual(first["messages"][0]["content"], MEMORY_MODEL_SYSTEM_PROMPT)

    def test_notebook_is_valid_and_prompt_matches(self) -> None:
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        all_code = "\n".join(
            "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
        )
        # Ensure exact same system prompt text is embedded in notebook
        self.assertIn("HeliosGrid-Memory", all_code)
        self.assertIn("UNKNOWN: I do not have that information in my memory.", all_code)
        self.assertIn("save_pretrained_gguf", all_code)
        self.assertIn("Modelfile", all_code)
        self.assertIn("qwen-2.5", all_code)

    def test_generator_does_not_reference_benchmark_or_updated_docs(self) -> None:
        src = (ROOT / "memo_pipeline" / "generate_reflections.py").read_text(encoding="utf-8")
        # Guarantee zero leakage: only allowed in docstring comment, never loaded
        self.assertNotIn("eval_benchmark.json\")", src)
        self.assertNotIn("updated_docs /", src)
        self.assertNotIn("UPDATED_DOCS_DIR", src)


if __name__ == "__main__":
    unittest.main()
