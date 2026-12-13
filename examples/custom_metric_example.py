"""How to write your own metric and mix it with the built-ins.

Every metric is just a class with a `score(test_case) -> (float, reason)`
method. That's the whole contract -- the runner handles the rest (thresholds,
pass/fail, aggregation). Runs offline.

    python examples/custom_metric_example.py
"""

from evalforge.core.metric_base import Metric
from evalforge.core.models import EvalTestCase
from evalforge.metrics.composite import CompositeMetric
from evalforge.metrics.non_llm import ContextOverlapMetric


class HedgingMetric(Metric):
    """Penalise wishy-washy answers. 1.0 = confident, lower = lots of hedging.
    A silly-but-real example of a domain rule you might actually care about."""

    name = "no_hedging"
    _hedges = ["maybe", "perhaps", "possibly", "i think", "not sure", "might be"]

    def score(self, tc: EvalTestCase):
        low = tc.actual_output.lower()
        hits = sum(low.count(h) for h in self._hedges)
        # each hedge costs 0.25, floored at 0
        score = max(0.0, 1.0 - 0.25 * hits)
        return score, f"{hits} hedging phrase(s) found"


confident = EvalTestCase(
    input="What's the refund window?",
    actual_output="The refund window is 30 days [1].",
    retrieval_context=["The refund window is 30 days."],
)
wishy = EvalTestCase(
    input="What's the refund window?",
    actual_output="I think it might possibly be around 30 days, but I'm not sure.",
    retrieval_context=["The refund window is 30 days."],
)

metric = HedgingMetric(threshold=0.75)
for label, tc in [("confident", confident), ("wishy-washy", wishy)]:
    r = metric.evaluate(tc)
    print(f"{label:<12} score={r.score:.2f}  passed={r.passed}  ({r.reason})")

# combine your metric with a built-in into one weighted "quality" number
print("\nComposite (70% grounding + 30% no-hedging):")
composite = CompositeMetric(
    name="quality",
    components=[(ContextOverlapMetric(), 0.7), (HedgingMetric(), 0.3)],
    threshold=0.7,
)
for label, tc in [("confident", confident), ("wishy-washy", wishy)]:
    r = composite.evaluate(tc)
    print(f"  {label:<12} score={r.score:.2f}  passed={r.passed}")
