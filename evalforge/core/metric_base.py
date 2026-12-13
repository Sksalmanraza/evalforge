"""The one interface every metric implements.

The whole point: the runner shouldn't care whether a metric costs money (an LLM
judge) or is free (a regex or a token-overlap heuristic). Both take a test case
and hand back a MetricResult. LLM metrics are wrapped so they conform to this
same shape (see metrics/builtin.py).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from evalforge.core.models import EvalTestCase, MetricResult


class Metric(ABC):
    # subclasses set these
    name: str = "unnamed"
    cost: str = "heuristic"          # "heuristic" or "llm"

    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold

    @abstractmethod
    def score(self, tc: EvalTestCase) -> tuple[float, str | None]:
        """Return (score in 0..1, optional human-readable reason)."""
        raise NotImplementedError

    def evaluate(self, tc: EvalTestCase) -> MetricResult:
        value, reason = self.score(tc)
        value = max(0.0, min(1.0, float(value)))   # clamp, cheap insurance
        return MetricResult(
            metric_name=self.name,
            score=round(value, 4),
            threshold=self.threshold,
            passed=value >= self.threshold,
            reason=reason,
            cost=self.cost,
        )
