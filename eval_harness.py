"""Async LLM prompt evaluation harness with groundedness, keyword recall, and HTML reporting."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import html
from typing import Awaitable, Callable


@dataclass(frozen=True)
class EvalCase:
    """Single golden dataset prompt evaluation case."""

    case_id: str
    prompt: str
    expected_answer: str
    required_keywords: list[str]
    source_context: str


@dataclass(frozen=True)
class CaseResult:
    """Evaluation scores for a single case."""

    case_id: str
    output: str
    exact_match: bool
    keyword_recall: float
    groundedness: float
    latency_ms: float
    estimated_cost_usd: float


@dataclass(frozen=True)
class EvalSummary:
    """Aggregate summary across an evaluation run."""

    total_cases: int
    exact_match_rate: float
    avg_keyword_recall: float
    avg_groundedness: float
    avg_latency_ms: float
    total_cost_usd: float
    results: list[CaseResult]


def score_keyword_recall(output: str, keywords: list[str]) -> float:
    """Fraction of required keywords found case-insensitively in output."""
    if not keywords:
        return 1.0
    lowered = output.lower()
    hits = sum(1 for kw in keywords if kw.lower() in lowered)
    return round(hits / len(keywords), 4)


def score_groundedness(output: str, context: str) -> float:
    """Token overlap ratio of output words supported by source_context."""
    out_tokens = {tok.strip(".,!?;:").lower() for tok in output.split() if len(tok) > 3}
    if not out_tokens:
        return 1.0
    ctx_tokens = {tok.strip(".,!?;:").lower() for tok in context.split() if len(tok) > 3}
    grounded = sum(1 for tok in out_tokens if tok in ctx_tokens)
    return round(grounded / len(out_tokens), 4)


async def run_evaluation(
    cases: list[EvalCase],
    model_fn: Callable[[str], Awaitable[tuple[str, float, float]]],
    concurrency: int = 4,
) -> EvalSummary:
    """Execute golden dataset cases concurrently and aggregate quality/cost metrics.

    `model_fn(prompt)` must return `(output_text, latency_ms, estimated_cost_usd)`.
    """
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def _eval_one(case: EvalCase) -> CaseResult:
        async with semaphore:
            output, latency_ms, cost_usd = await model_fn(case.prompt)
            return CaseResult(
                case_id=case.case_id,
                output=output,
                exact_match=(output.strip().lower() == case.expected_answer.strip().lower()),
                keyword_recall=score_keyword_recall(output, case.required_keywords),
                groundedness=score_groundedness(output, case.source_context),
                latency_ms=round(latency_ms, 2),
                estimated_cost_usd=round(cost_usd, 6),
            )

    results = list(await asyncio.gather(*(_eval_one(c) for c in cases)))
    n = len(results)
    if n == 0:
        return EvalSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0, [])

    return EvalSummary(
        total_cases=n,
        exact_match_rate=round(sum(1 for r in results if r.exact_match) / n, 4),
        avg_keyword_recall=round(sum(r.keyword_recall for r in results) / n, 4),
        avg_groundedness=round(sum(r.groundedness for r in results) / n, 4),
        avg_latency_ms=round(sum(r.latency_ms for r in results) / n, 2),
        total_cost_usd=round(sum(r.estimated_cost_usd for r in results), 6),
        results=results,
    )


def render_html_report(summary: EvalSummary) -> str:
    """Render an XSS-safe standalone HTML evaluation report."""
    rows = "".join(
        "<tr>"
        f"<td>{html.escape(r.case_id)}</td>"
        f"<td>{'PASS' if r.exact_match else 'PARTIAL'}</td>"
        f"<td>{r.keyword_recall:.2f}</td>"
        f"<td>{r.groundedness:.2f}</td>"
        f"<td>{r.latency_ms:.1f} ms</td>"
        f"<td>${r.estimated_cost_usd:.6f}</td>"
        "</tr>"
        for r in summary.results
    )
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<title>LLM Evaluation Report</title></head><body>"
        "<h1>LLM Evaluation Summary</h1>"
        f"<p>Cases: {summary.total_cases} | Exact Match: {summary.exact_match_rate:.2%} | "
        f"Avg Keyword Recall: {summary.avg_keyword_recall:.2%} | "
        f"Avg Groundedness: {summary.avg_groundedness:.2%} | "
        f"Avg Latency: {summary.avg_latency_ms:.1f} ms | "
        f"Total Cost: ${summary.total_cost_usd:.6f}</p>"
        "<table border='1'><thead><tr>"
        "<th>Case</th><th>Match</th><th>Recall</th><th>Groundedness</th><th>Latency</th><th>Cost</th>"
        f"</tr></thead><tbody>{rows}</tbody></table></body></html>"
    )
