"""Unit tests for the multi-run comparison table utility."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.compare_models import extract_columns, format_comparison_markdown

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "evaluation" / "results" / "summary_metrics.json"


class TestCompareModels(unittest.TestCase):
    def test_single_summary_renders_rag_and_memo(self) -> None:
        cols = extract_columns([SUMMARY_PATH])
        self.assertEqual([c[0] for c in cols], ["Hybrid RAG", "MeMo"])
        md = format_comparison_markdown(cols)
        self.assertIn("85.0%", md)
        self.assertIn("33.0%", md)
        self.assertIn("Overall Acc (50 Qs)", md)

    def test_multi_summary_dedups_rag_and_labels_memo_runs(self) -> None:
        base = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "summary_metrics_1.5b.json"
            p2 = Path(tmp) / "summary_metrics_3b.json"
            p1.write_text(json.dumps(base), encoding="utf-8")
            p2.write_text(json.dumps(base), encoding="utf-8")
            cols = extract_columns([p1, p2])
            self.assertEqual([c[0] for c in cols], ["Hybrid RAG", "MeMo (1.5b)", "MeMo (3b)"])
            md = format_comparison_markdown(cols)
            self.assertIn("MeMo (1.5b)", md)
            self.assertIn("MeMo (3b)", md)


if __name__ == "__main__":
    unittest.main()
