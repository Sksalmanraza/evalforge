"""One place to turn a metric *name* into a metric *instance*.

The runner and CLI only ever deal in strings ("faithfulness", "context_overlap"
...). This module is where those strings get resolved. Heuristic metrics build
immediately; LLM metrics build lazily and will complain at run time if there's
no API key.
"""

from __future__ import annotations

from evalforge.core.metric_base import Metric
from evalforge.metrics.builtin import DeepEvalMetric, is_llm_metric
from evalforge.metrics.custom_dag import SupportAnswerDAG
from evalforge.metrics.custom_geval import GEvalRubricMetric, available_rubrics
from evalforge.metrics.non_llm import (
    CitationFormatMetric,
    ContextOverlapMetric,
    KeywordRecallMetric,
    PIILeakMetric,
    RefusalMetric,
    ResponseLengthMetric,
)

# heuristic metrics -- free, offline, deterministic
_HEURISTIC = {
    "context_overlap": ContextOverlapMetric,
    "keyword_recall": KeywordRecallMetric,
    "response_length": ResponseLengthMetric,
    "citation_format": CitationFormatMetric,
    "pii_leak": PIILeakMetric,
    "refusal": RefusalMetric,
    "support_answer_dag": SupportAnswerDAG,
}


def build_metric(name: str, threshold: float = 0.7) -> Metric:
    if name in _HEURISTIC:
        return _HEURISTIC[name](threshold=threshold)
    if is_llm_metric(name):
        return DeepEvalMetric(name, threshold=threshold)
    if name in available_rubrics():
        return GEvalRubricMetric(name, threshold=threshold)
    raise ValueError(
        f"unknown metric '{name}'. Available: {', '.join(list_metrics())}"
    )


def list_metrics() -> list[str]:
    return sorted(list(_HEURISTIC) + ["faithfulness", "answer_relevancy",
                                       "contextual_precision", "contextual_recall",
                                       "contextual_relevancy"] + available_rubrics())


def heuristic_metrics() -> list[str]:
    """The subset that runs with no API key."""
    return sorted(_HEURISTIC)
