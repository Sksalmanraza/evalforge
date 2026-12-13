"""Compare two stored runs, metric by metric, with statistical significance.

Pulls the per-case scores for each shared metric out of the store and runs a
paired bootstrap. The output is the table you actually want in a PR review:
which metric moved, by how much, and whether that move is real or noise.
"""

from __future__ import annotations

from evalforge.comparison.stats import paired_bootstrap
from evalforge.core.store import EvalStore


def compare_runs(store: EvalStore, run_a: str, run_b: str) -> dict:
    ra = store.get_run(run_a)
    rb = store.get_run(run_b)
    if ra is None:
        raise ValueError(f"run not found: {run_a}")
    if rb is None:
        raise ValueError(f"run not found: {run_b}")

    metrics_a = {r["metric_name"] for r in ra["results"]}
    metrics_b = {r["metric_name"] for r in rb["results"]}
    shared = sorted(metrics_a & metrics_b)

    comparisons = {}
    for metric in shared:
        a_scores = store.get_scores(run_a, metric)
        b_scores = store.get_scores(run_b, metric)
        # paired test needs equal length; if the datasets differed, fall back
        # to comparing means only rather than lying about significance
        if len(a_scores) == len(b_scores) and a_scores:
            comparisons[metric] = paired_bootstrap(a_scores, b_scores)
        else:
            from evalforge.comparison.stats import mean
            comparisons[metric] = {
                "mean_a": round(mean(a_scores), 4),
                "mean_b": round(mean(b_scores), 4),
                "delta": round(mean(b_scores) - mean(a_scores), 4),
                "ci_95": None,
                "p_value": None,
                "significant": None,
                "n": None,
                "note": "unpaired (case counts differ) -- means only",
            }

    return {
        "run_a": {"id": run_a, "config": ra["config_name"]},
        "run_b": {"id": run_b, "config": rb["config_name"]},
        "metrics": comparisons,
    }


def format_table(comparison: dict) -> str:
    a = comparison["run_a"]
    b = comparison["run_b"]
    lines = [
        f"A = {a['id']} ({a['config']})    B = {b['id']} ({b['config']})",
        "",
        f"{'metric':<24}{'A':>8}{'B':>8}{'delta':>9}{'p':>9}  sig",
        "-" * 62,
    ]
    for metric, c in comparison["metrics"].items():
        p = "-" if c["p_value"] is None else f"{c['p_value']:.3f}"
        sig = {True: "YES", False: "no", None: "?"}[c["significant"]]
        lines.append(
            f"{metric:<24}{c['mean_a']:>8.3f}{c['mean_b']:>8.3f}"
            f"{c['delta']:>+9.3f}{p:>9}  {sig}"
        )
    return "\n".join(lines)
