"""The data structures the rest of EvalForge is built on.

Kept deliberately small. A test case goes in, a MetricResult comes out per
metric, those get bundled into an EvalResult (one per case), and a bunch of
EvalResults make an EvalRun. That's the whole object graph.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, Field


def _now() -> datetime:
    # timezone-aware; datetime.utcnow() is deprecated in 3.12+
    return datetime.now(UTC)


def _short_id() -> str:
    return uuid4().hex[:8]


class MetricName(StrEnum):
    """The metric names we ship with. Custom metrics use their own string name."""

    # LLM-judged (need an API key)
    FAITHFULNESS = "faithfulness"
    ANSWER_RELEVANCY = "answer_relevancy"
    CONTEXTUAL_PRECISION = "contextual_precision"
    CONTEXTUAL_RECALL = "contextual_recall"
    CONTEXTUAL_RELEVANCY = "contextual_relevancy"

    # heuristic / offline
    CONTEXT_OVERLAP = "context_overlap"
    KEYWORD_RECALL = "keyword_recall"
    RESPONSE_LENGTH = "response_length"
    CITATION_FORMAT = "citation_format"
    PII_LEAK = "pii_leak"
    REFUSAL = "refusal"


class EvalTestCase(BaseModel):
    """A single thing we want to score."""

    id: str = Field(default_factory=_short_id)
    input: str                                       # the user's question
    actual_output: str                               # what the pipeline answered
    retrieval_context: list[str] = Field(default_factory=list)
    expected_output: str | None = None               # ground truth, if we have it
    metadata: dict = Field(default_factory=dict)     # domain, difficulty, tags...


class MetricResult(BaseModel):
    """One metric's verdict on one test case."""

    metric_name: str
    score: float
    threshold: float
    passed: bool
    reason: str | None = None
    # how the score was produced: "heuristic" (free/offline) or "llm" (judged)
    cost: str = "heuristic"


class EvalResult(BaseModel):
    """All metric verdicts for a single test case."""

    test_case_id: str
    run_id: str
    timestamp: datetime = Field(default_factory=_now)
    config_name: str = "default"
    metric_results: list[MetricResult] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """A case passes only if every metric passed."""
        return all(mr.passed for mr in self.metric_results)


class EvalRun(BaseModel):
    """A whole evaluation across a dataset."""

    run_id: str
    config_name: str
    dataset_version: str
    timestamp: datetime = Field(default_factory=_now)
    results: list[EvalResult] = Field(default_factory=list)
    summary: dict = Field(default_factory=dict)
