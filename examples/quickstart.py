"""Quickstart: score a dataset and persist the run. Runs fully offline.

    python examples/quickstart.py
"""

from evalforge.core.runner import EvalRunner
from evalforge.core.store import EvalStore
from evalforge.datasets import load

dataset = load("golden_datasets/v1_basic.json")
print(f"Loaded {len(dataset)} test cases\n")

runner = EvalRunner(metrics=["context_overlap", "keyword_recall", "citation_format"])
run = runner.run(dataset, config_name="quickstart")

for metric, stats in run.summary.items():
    print(f"  {metric:<20} mean={stats['mean']:.3f}  pass_rate={stats['pass_rate']:.0%}")

EvalStore("evalforge.db").save_run(run)
print(f"\nSaved run {run.run_id}. See it with: evalforge history")
