"""Day 1 unit tests: corpus integrity, benchmark schema, and LLM failover."""

from __future__ import annotations

import json
import re
import unittest
from collections import Counter
from pathlib import Path

from utils.llm_client import LLMClientError, UnifiedLLMClient

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw_docs"
UPD_DIR = ROOT / "data" / "updated_docs"
BENCHMARK_PATH = ROOT / "data" / "eval_benchmark.json"


class TestDay1CorpusAndBenchmark(unittest.TestCase):
    def test_doc_counts_and_categories(self) -> None:
        raw_files = sorted(RAW_DIR.rglob("*.md"))
        upd_files = sorted(UPD_DIR.rglob("*.md"))
        self.assertGreaterEqual(len(raw_files), 35)
        self.assertLessEqual(len(raw_files), 40)
        self.assertEqual(len(upd_files), 10)
        # Every updated doc must overwrite an existing raw doc
        for upd in upd_files:
            rel = upd.relative_to(UPD_DIR)
            self.assertTrue((RAW_DIR / rel).exists(), f"Orphan updated doc: {rel}")

    def test_all_internal_links_resolve(self) -> None:
        pattern = re.compile(r"\[[^\]]+\]\(([^)]+\.md)\)")
        for md in RAW_DIR.rglob("*.md"):
            text = md.read_text(encoding="utf-8")
            for target in pattern.findall(text):
                resolved = (md.parent / target).resolve()
                self.assertTrue(resolved.exists(), f"Broken link in {md}: {target}")

    def test_benchmark_distribution_and_schema(self) -> None:
        data = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(data), 50)
        counts = Counter(q["type"] for q in data)
        self.assertEqual(
            dict(counts),
            {
                "single_hop": 15,
                "multi_hop": 15,
                "unanswerable": 10,
                "updated_fact": 10,
            },
        )
        for q in data:
            self.assertIn("id", q)
            self.assertIn("question", q)
            self.assertIn("expected_answer", q)
            for src in q["source_docs"]:
                self.assertTrue((RAW_DIR / src).exists(), f"{q['id']} missing {src}")
            if q["type"] == "updated_fact":
                self.assertIn("old_answer", q)
                self.assertIn("updated_answer", q)
                self.assertTrue((ROOT / q["updated_doc_path"]).exists())


class FakeRateLimitError(RuntimeError):
    status_code = 429


class FakeTransientError(RuntimeError):
    status_code = 500


class TestLLMClientFailover(unittest.TestCase):
    def test_primary_succeeds_without_fallback(self) -> None:
        calls: list[str] = []

        def transport(slot, prompt, **_kwargs):
            calls.append(f"{slot.slot_name}:{slot.model}")
            return ("ok primary", 12, 8)

        client = UnifiedLLMClient(
            primary_api_key="p-key",
            primary_model="gemini-4-hydrogen",
            backup_api_key="b-key",
            backup_model="gemini-3.5-flash-lite",
            _transport=transport,
            _sleep=lambda _s: None,
        )
        resp = client.generate("hello")
        self.assertEqual(resp.text, "ok primary")
        self.assertEqual(resp.key_slot, "primary")
        self.assertEqual(resp.model_used, "gemini-4-hydrogen")
        self.assertFalse(resp.fell_back)
        self.assertEqual(resp.total_tokens, 20)
        self.assertEqual(calls, ["primary:gemini-4-hydrogen"])

    def test_failover_immediately_on_429(self) -> None:
        calls: list[str] = []

        def transport(slot, prompt, **_kwargs):
            calls.append(f"{slot.slot_name}:{slot.model}")
            if slot.slot_name == "primary":
                raise FakeRateLimitError("HTTP 429 RESOURCE_EXHAUSTED")
            return ("ok backup", 10, 5)

        client = UnifiedLLMClient(
            primary_api_key="p-key",
            primary_model="gemini-4-hydrogen",
            backup_api_key="gsk_backup",
            backup_model="llama-3.3-70b-versatile",
            _transport=transport,
            _sleep=lambda _s: None,
        )
        resp = client.generate("hello")
        self.assertEqual(resp.text, "ok backup")
        self.assertEqual(resp.key_slot, "backup")
        self.assertEqual(resp.provider_used, "openai_compat")
        self.assertTrue(resp.fell_back)
        self.assertIn("429", resp.fallback_reason or "")
        self.assertEqual(calls, ["primary:gemini-4-hydrogen", "backup:llama-3.3-70b-versatile"])

    def test_transient_retry_then_success(self) -> None:
        state = {"count": 0}
        sleeps: list[float] = []

        def transport(slot, prompt, **_kwargs):
            state["count"] += 1
            if state["count"] < 3:
                raise FakeTransientError("HTTP 500 internal error")
            return ("recovered", 7, 3)

        client = UnifiedLLMClient(
            primary_api_key="p-key",
            primary_model="gemini-4-hydrogen",
            backup_api_key="b-key",
            backup_model="gemini-3.5-flash-lite",
            max_retries=2,
            backoff_base_seconds=0.5,
            _transport=transport,
            _sleep=sleeps.append,
        )
        resp = client.generate("hello")
        self.assertEqual(resp.text, "recovered")
        self.assertFalse(resp.fell_back)
        self.assertEqual(resp.attempts, 3)
        self.assertEqual(sleeps, [0.5, 1.0])

    def test_raises_when_no_keys_configured(self) -> None:
        client = UnifiedLLMClient(primary_api_key="", backup_api_key="")
        with self.assertRaises(LLMClientError):
            client.generate("hello")


if __name__ == "__main__":
    unittest.main()
