"""Unit tests for MeMo-v3 global catalog reflections (zero leakage + completeness)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from memo_pipeline.constants import MEMORY_MODEL_SYSTEM_PROMPT
from memo_pipeline.generate_global_reflections import build_global_catalog_rows

ROOT = Path(__file__).resolve().parent.parent


class TestGlobalCatalogReflections(unittest.TestCase):
    def test_catalog_rows_complete_and_prompt_locked(self) -> None:
        rows = build_global_catalog_rows()
        self.assertGreaterEqual(len(rows), 45)
        for r in rows:
            self.assertEqual(r["messages"][0]["content"], MEMORY_MODEL_SYSTEM_PROMPT)

        teams_ans = next(r["messages"][2]["content"] for r in rows if r["metadata"]["kind"] == "catalog_teams")
        for tid in ("TEAM-ATLAS", "TEAM-AURORA", "TEAM-MERIDIAN", "TEAM-QUASAR", "TEAM-SENTINEL", "TEAM-SOLSTICE"):
            self.assertIn(tid, teams_ans)

        incs_ans = next(r["messages"][2]["content"] for r in rows if r["metadata"]["kind"] == "catalog_incidents")
        for iid in ("INC-2025-014", "INC-2025-041", "INC-2026-031"):
            self.assertIn(iid, incs_ans)

    def test_zero_precomputed_test_answers_or_benchmark_reads(self) -> None:
        src = (ROOT / "memo_pipeline" / "generate_global_reflections.py").read_text(encoding="utf-8")
        # Only raw_docs may be opened — never benchmark files
        self.assertNotIn("BENCH_PATH", src)
        self.assertNotIn("global_agg_benchmark.json\")", src)

        rows = build_global_catalog_rows()
        all_answers = " ".join(r["messages"][2]["content"] for r in rows)
        # Verify we did NOT hardcode computed benchmark rollups!
        for precomputed in ("75 engineers total", "$7.01M", "$7,010K", "500 minutes total", "62.5 minutes", "$2.35M", "$2.13M"):
            self.assertNotIn(precomputed, all_answers)


if __name__ == "__main__":
    unittest.main()
