"""Wrappers that make DeepEval's LLM-judged metrics look like our Metric.

Everything DeepEval-related is imported *inside* the methods on purpose. That
way the whole toolkit still imports and runs when deepeval isn't installed --
you only pay the import (and the API bill) when you actually ask for an LLM
metric. If the key or the library is missing we raise a clear error instead of
a mystery ImportError three layers down.
"""

from __future__ import annotations

import os

from evalforge.core.metric_base import Metric
from evalforge.core.models import EvalTestCase

# maps our metric name -> DeepEval class name
_DEEPEVAL_METRICS = {
    "faithfulness": "FaithfulnessMetric",
    "answer_relevancy": "AnswerRelevancyMetric",
    "contextual_precision": "ContextualPrecisionMetric",
    "contextual_recall": "ContextualRecallMetric",
    "contextual_relevancy": "ContextualRelevancyMetric",
}


def _require_key():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "This metric uses an LLM judge and needs OPENAI_API_KEY set. "
            "Either export a key, or stick to the heuristic metrics "
            "(context_overlap, keyword_recall, response_length, citation_format, "
            "pii_leak) which run offline for free."
        )


class DeepEvalMetric(Metric):
    """Adapter around a single DeepEval metric."""

    cost = "llm"

    def __init__(self, metric_key: str, threshold: float = 0.7, judge_model: str = "gpt-4o"):
        super().__init__(threshold)
        if metric_key not in _DEEPEVAL_METRICS:
            raise ValueError(f"unknown deepeval metric: {metric_key}")
        self.name = metric_key
        self.judge_model = judge_model
        self._class_name = _DEEPEVAL_METRICS[metric_key]

    def _build(self):
        _require_key()
        try:
            import deepeval.metrics as de
        except ImportError as e:  # pragma: no cover - depends on optional install
            raise RuntimeError(
                "deepeval isn't installed. Install the LLM extras: "
                "pip install 'evalforge[llm]'"
            ) from e
        cls = getattr(de, self._class_name)
        return cls(threshold=self.threshold, model=self.judge_model)

    def score(self, tc: EvalTestCase):
        metric = self._build()   # first: raises a clear error if key or library is missing
        from deepeval.test_case import LLMTestCase

        de_tc = LLMTestCase(
            input=tc.input,
            actual_output=tc.actual_output,
            retrieval_context=tc.retrieval_context or None,
            expected_output=tc.expected_output,
        )
        metric.measure(de_tc)
        return float(metric.score), metric.reason


def is_llm_metric(name: str) -> bool:
    return name in _DEEPEVAL_METRICS
