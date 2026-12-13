"""A DAG (decision-tree) metric.

The idea I'm trying to demonstrate here: not every judgement needs an LLM. Some
quality checks are objective and can be expressed as a decision tree, which
makes them free, instant, and 100% reproducible. This one grades a
customer-support answer:

    has content? --no--> 0.0
        |yes
    refused a normal question? --yes--> 0.2
        |no
    grounded in the retrieved context? --no--> 0.5
        |yes
    cites its source? --no--> 0.8
        |yes
    --> 1.0

You walk the tree once, you land on a leaf, that's the score. No randomness, no
API bill. This is the deterministic counterpart to the GEval rubric metrics.
"""

from __future__ import annotations

from evalforge.core.metric_base import Metric
from evalforge.core.models import EvalTestCase
from evalforge.metrics.non_llm import (
    CitationFormatMetric,
    ContextOverlapMetric,
    RefusalMetric,
)


class SupportAnswerDAG(Metric):
    name = "support_answer_dag"

    def __init__(self, threshold: float = 0.7, grounding_cutoff: float = 0.3):
        super().__init__(threshold)
        self.grounding_cutoff = grounding_cutoff
        self._refusal = RefusalMetric()
        self._overlap = ContextOverlapMetric()
        self._cite = CitationFormatMetric()

    def score(self, tc: EvalTestCase):
        if not tc.actual_output.strip():
            return 0.0, "leaf: empty answer"

        refused = self._refusal.score(tc)[0] == 0.0
        if refused:
            # refusing a normal support question is bad, but not as bad as silence
            return 0.2, "leaf: refused a standard question"

        overlap, _ = self._overlap.score(tc)
        if overlap < self.grounding_cutoff:
            return 0.5, f"leaf: weak grounding (overlap {overlap:.2f})"

        cited = self._cite.score(tc)[0] == 1.0
        if not cited:
            return 0.8, "leaf: grounded but uncited"

        return 1.0, "leaf: grounded and cited"
