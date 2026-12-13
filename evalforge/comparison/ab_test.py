"""Compare two stored runs, metric by metric, with statistical significance.

Joins the per-case scores for each shared metric on case ID and runs a paired
bootstrap. The output is the table you actually want in a PR review: which
metric moved, by how much, and whether that move is real or noise.

A paired test is only valid if each pair really is the same test case, so runs
over different case sets are rejected rather than compared approximately.
"""

from __future__ import annotations

from evalforge.comparison.stats import paired_bootstrap
from evalforge.core.store import EvalStore


class RunNotFoundError(ValueError):
    """The requested run ID isn't in the store."""


def compare_runs(store: EvalStore, run_a: str, run_b: str) -> dict:
    ra = _get_run(store, run_a)
    rb = _get_run(store, run_b)
    scores_a = _scores_by_metric(ra)
    scores_b = _scores_by_metric(rb)

    shared = sorted(scores_a.keys() & scores_b.keys())
    if not shared:
        raise ValueError(f"runs {run_a} and {run_b} have no metrics in common")

    comparisons = {}
    for metric in shared:
        a, b = scores_a[metric], scores_b[metric]
        _require_same_cases(run_a, a, run_b, b)
        case_ids = sorted(a)
        comparisons[metric] = paired_bootstrap(
            [a[cid] for cid in case_ids],
            [b[cid] for cid in case_ids],
        )

    return {
        "run_a": {"id": run_a, "config": ra["config_name"]},
        "run_b": {"id": run_b, "config": rb["config_name"]},
        "metrics": comparisons,
    }


def _get_run(store: EvalStore, run_id: str) -> dict:
    run = store.get_run(run_id)
    if run is None:
        raise RunNotFoundError(f"run not found: {run_id}")
    return run


def _scores_by_metric(run: dict) -> dict[str, dict[str, float]]:
    """{metric: {case_id: score}} for one stored run."""
    scores: dict[str, dict[str, float]] = {}
    for row in run["results"]:
        by_case = scores.setdefault(row["metric_name"], {})
        if row["test_case_id"] in by_case:
            raise ValueError(
                f"run {run['run_id']} has case id {row['test_case_id']!r} more than once, "
                "so its scores can't be paired"
            )
        by_case[row["test_case_id"]] = row["score"]
    return scores


def _require_same_cases(run_a: str, a: dict, run_b: str, b: dict) -> None:
    if a.keys() == b.keys():
        return
    parts = []
    for run_id, only in ((run_a, a.keys() - b.keys()), (run_b, b.keys() - a.keys())):
        if only:
            shown = ", ".join(sorted(only)[:5]) + (", ..." if len(only) > 5 else "")
            parts.append(f"{len(only)} only in {run_id} ({shown})")
    raise ValueError(
        "can't compare: the runs don't cover the same test cases -- "
        + "; ".join(parts)
        + ". Re-run both configs on the same dataset."
    )


def format_table(comparison: dict) -> str:
    a = comparison["run_a"]
    b = comparison["run_b"]
    lines = [
        f"A = {a['id']} ({a['config']})    B = {b['id']} ({b['config']})",
        "",
        f"{'metric':<24}{'A':>8}{'B':>8}{'delta':>9}{'95% CI':>19}{'p':>9}  sig",
        "-" * 82,
    ]
    for metric, c in comparison["metrics"].items():
        ci = f"[{c['ci_95'][0]:+.3f}, {c['ci_95'][1]:+.3f}]"
        p = "<0.001" if c["p_value"] < 0.001 else f"{c['p_value']:.3f}"
        lines.append(
            f"{metric:<24}{c['mean_a']:>8.3f}{c['mean_b']:>8.3f}"
            f"{c['delta']:>+9.3f}{ci:>19}{p:>9}  {'YES' if c['significant'] else 'no'}"
        )
    return "\n".join(lines)
