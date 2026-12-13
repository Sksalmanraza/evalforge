"""Combine several metrics into one weighted score.

Handy when a product owner wants a single "quality number" but you know that
number should really be, say, 50% faithfulness + 30% completeness + 20%
citation format. The composite passes only if the blended score clears the
threshold.
"""

from __future__ import annotations

from evalforge.core.metric_base import Metric
from evalforge.core.models import EvalTestCase


class CompositeMetric(Metric):
    def __init__(self, name: str, components: list[tuple[Metric, float]], threshold: float = 0.7):
        super().__init__(threshold)
        self.name = name
        self.components = components
        total = sum(w for _, w in components)
        if total <= 0:
            raise ValueError("component weights must sum to something positive")
        self._total = total
        # if any component is an LLM metric, the composite costs money
        self.cost = "llm" if any(m.cost == "llm" for m, _ in components) else "heuristic"

    def score(self, tc: EvalTestCase):
        blended = 0.0
        parts = []
        for metric, weight in self.components:
            s, _ = metric.score(tc)
            blended += s * weight
            parts.append(f"{metric.name}={s:.2f}(w{weight:g})")
        blended /= self._total
        return blended, "; ".join(parts)
