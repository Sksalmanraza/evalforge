"""The data structures the rest of EvalForge is built on.

Kept deliberately small. A test case goes in, a MetricResult comes out per
metric, those get bundled into an EvalResult (one per case), and a bunch of
EvalResults make an EvalRun. That's the whole object graph.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


def _now() -> datetime:
    # timezone-aware; datetime.utcnow() is deprecated in 3.12+
    return datetime.now(UTC)


def stable_case_id(input_text: str) -> str:
    """ID for a case that didn't come with one: same question, same ID, every load."""
    return "tc-" + hashlib.sha256(input_text.encode("utf-8")).hexdigest()[:12]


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

    id: str = ""                                     # hash of `input` if not given
    input: str                                       # the user's question
    actual_output: str                               # what the pipeline answered
    retrieval_context: list[str] = Field(default_factory=list)
    expected_output: str | None = None               # ground truth, if we have it
    metadata: dict = Field(default_factory=dict)     # domain, difficulty, tags...

    @model_validator(mode="before")
    @classmethod
    def _fill_missing_id(cls, data):
        # Run comparison joins on this ID, so it must never be random or None.
        if isinstance(data, dict) and isinstance(data.get("input"), str):
            case_id = data.get("id")
            if case_id is None or (isinstance(case_id, str) and not case_id.strip()):
                return {**data, "id": stable_case_id(data["input"])}
        return data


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
