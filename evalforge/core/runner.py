"""The runner: take a dataset + a list of metric names, produce an EvalRun.

It doesn't know or care whether a metric is an LLM judge or a regex. It resolves
names through the registry, evaluates each case against each metric, and rolls
the results up into a summary. That's the whole job.
"""

from __future__ import annotations

from collections import defaultdict
from uuid import uuid4

from evalforge.core.models import EvalResult, EvalRun, EvalTestCase
from evalforge.metrics import build_metric


class EvalRunner:
    def __init__(self, metrics: list[str] | None = None, thresholds: dict[str, float] | None = None):
        self.metric_names = metrics or ["context_overlap", "keyword_recall"]
        self.thresholds = thresholds or {}
        # build once, reuse across cases
        self._metrics = [
            build_metric(name, self.thresholds.get(name, 0.7))
            for name in self.metric_names
        ]

    def evaluate_single(self, tc: EvalTestCase, run_id: str, config_name: str) -> EvalResult:
        results = [m.evaluate(tc) for m in self._metrics]
        return EvalResult(
            test_case_id=tc.id,
            run_id=run_id,
            config_name=config_name,
            metric_results=results,
            metadata=tc.metadata,
        )

    def run(self, dataset: list[EvalTestCase], config_name: str = "default",
            dataset_version: str = "v1") -> EvalRun:
        run_id = f"run-{uuid4().hex[:8]}"
        results = [self.evaluate_single(tc, run_id, config_name) for tc in dataset]
        return EvalRun(
            run_id=run_id,
            config_name=config_name,
            dataset_version=dataset_version,
            results=results,
            summary=summarize(results),
        )


def summarize(results: list[EvalResult]) -> dict:
    """Per-metric aggregates across every case in a run."""
    by_metric: dict[str, list[float]] = defaultdict(list)
    pass_by_metric: dict[str, list[bool]] = defaultdict(list)

    for r in results:
        for mr in r.metric_results:
            by_metric[mr.metric_name].append(mr.score)
            pass_by_metric[mr.metric_name].append(mr.passed)

    summary = {}
    for metric, scores in by_metric.items():
        passes = pass_by_metric[metric]
        summary[metric] = {
            "mean": round(sum(scores) / len(scores), 4),
            "min": round(min(scores), 4),
            "max": round(max(scores), 4),
            "pass_rate": round(sum(passes) / len(passes), 4),
            "n": len(scores),
        }
    return summary
