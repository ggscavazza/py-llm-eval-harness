"""Unit tests for the async LLM evaluation harness."""

import asyncio
import unittest

from eval_harness import EvalCase, render_html_report, run_evaluation


class TestEvalHarness(unittest.TestCase):
    def test_runs_concurrent_eval_and_renders_safe_html(self) -> None:
        cases = [
            EvalCase(
                case_id="rag-01",
                prompt="Summarize refund policy",
                expected_answer="Refunds allowed within 30 days",
                required_keywords=["refunds", "30 days"],
                source_context="Customer refunds allowed within 30 days of purchase.",
            ),
            EvalCase(
                case_id="xss-<script>alert(1)</script>",
                prompt="Return script tag",
                expected_answer="safe",
                required_keywords=["safe"],
                source_context="Sanitize untrusted output.",
            ),
        ]

        async def fake_model(prompt: str) -> tuple[str, float, float]:
            if "refund" in prompt.lower():
                return ("Refunds allowed within 30 days", 12.5, 0.0004)
            return ("safe", 8.0, 0.0002)

        summary = asyncio.run(run_evaluation(cases, fake_model, concurrency=2))

        self.assertEqual(summary.total_cases, 2)
        self.assertEqual(summary.exact_match_rate, 1.0)
        self.assertEqual(summary.avg_keyword_recall, 1.0)
        self.assertAlmostEqual(summary.total_cost_usd, 0.0006, places=6)

        report = render_html_report(summary)
        self.assertIn("rag-01", report)
        self.assertIn("LLM Evaluation Summary", report)
        self.assertIn("xss-&lt;script&gt;alert(1)&lt;/script&gt;", report)
        self.assertNotIn("<script>alert(1)</script>", report)


if __name__ == "__main__":
    unittest.main()
