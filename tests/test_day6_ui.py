"""Day 6 unit tests: UI data helpers, result loading, filtering, and syntax check."""

from __future__ import annotations

import py_compile
import unittest
from pathlib import Path

from app.data_helpers import (
    PRESET_QUESTIONS,
    build_comparison_rows,
    filter_comparison_rows,
    load_eval_results,
)

ROOT = Path(__file__).resolve().parent.parent


class TestDay6UI(unittest.TestCase):
    def test_ui_compiles_cleanly(self) -> None:
        py_compile.compile(str(ROOT / "app" / "ui.py"), doraise=True)

    def test_load_saved_results_and_compare_rows(self) -> None:
        summary, detailed = load_eval_results()
        self.assertIsNotNone(summary)
        self.assertIsNotNone(detailed)
        assert detailed is not None

        rows = build_comparison_rows(detailed)
        self.assertEqual(len(rows), 50)

        memo_wins = filter_comparison_rows(rows, outcome="MeMo > RAG")
        self.assertEqual({r["q_id"] for r in memo_wins}, {"MH-04", "MH-05"})

        unans = filter_comparison_rows(rows, q_type="unanswerable")
        self.assertEqual(len(unans), 10)

    def test_presets_cover_all_categories(self) -> None:
        self.assertGreaterEqual(len(PRESET_QUESTIONS), 5)


if __name__ == "__main__":
    unittest.main()
