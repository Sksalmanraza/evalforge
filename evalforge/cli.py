"""EvalForge command line.

    evalforge evaluate golden_datasets/v1_basic.json
    evalforge history
    evalforge compare run-aaa run-bbb
    evalforge metrics
    evalforge dataset diff old.json new.json

The default metrics are the heuristic ones, so `evaluate` works with no API key
out of the box. Add LLM metrics (faithfulness, answer_relevancy, the geval
rubrics) once OPENAI_API_KEY is set.
"""

from __future__ import annotations

import json

import typer

from evalforge.comparison.ab_test import compare_runs, format_table
from evalforge.comparison.diagnosis import diagnose
from evalforge.core.runner import EvalRunner
from evalforge.core.store import EvalStore
from evalforge.datasets import content_hash
from evalforge.datasets import diff as dataset_diff
from evalforge.datasets import load as load_dataset
from evalforge.metrics import heuristic_metrics, list_metrics

app = typer.Typer(name="evalforge", help="A unified RAG evaluation toolkit.", no_args_is_help=True)
dataset_app = typer.Typer(help="Dataset commands.")
app.add_typer(dataset_app, name="dataset")

DEFAULT_METRICS = "context_overlap,keyword_recall,response_length,pii_leak"


@app.command()
def evaluate(
    dataset: str = typer.Argument(..., help="Path to a JSON or CSV dataset"),
    metrics: str = typer.Option(DEFAULT_METRICS, help="Comma-separated metric names"),
    config_name: str = typer.Option("default", help="Name of the RAG config under test"),
    threshold: float = typer.Option(
        0.7, min=0.0, max=1.0, help="Per-case pass/fail threshold, and the default gate"),
    fail_under: float | None = typer.Option(
        None, min=0.0, max=1.0,
        help="Exit 1 if any metric's mean is below this (default: --threshold)"),
    db: str = typer.Option("evalforge.db", help="SQLite path to store results"),
):
    """Run evaluation on a dataset and store the results.

    Exit codes: 0 = every metric's mean met the gate, 1 = at least one fell
    below it (the run is still saved), 2 = the evaluation couldn't run.
    """
    metric_list = [m.strip() for m in metrics.split(",") if m.strip()]
    try:
        cases = load_dataset(dataset)
        if not cases:
            raise ValueError(f"dataset {dataset} has no test cases")
        runner = EvalRunner(metrics=metric_list, thresholds={m: threshold for m in metric_list})
        run = runner.run(cases, config_name=config_name, dataset_version=content_hash(cases))
    except Exception as e:
        # anything, including a judge API failure: a crash must never look like exit 1,
        # which means "evaluated fine, scored too low"
        typer.secho(f"error: {type(e).__name__}: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from e

    gate = threshold if fail_under is None else fail_under
    below_gate = {m: s["mean"] for m, s in run.summary.items() if s["mean"] < gate}

    EvalStore(db).save_run(run)

    typer.echo("\n" + "=" * 62)
    typer.echo(f"EvalForge run {run.run_id}  |  config={config_name}  |  {len(cases)} cases")
    typer.echo("=" * 62)
    for metric, stats in run.summary.items():
        color = typer.colors.RED if metric in below_gate else typer.colors.GREEN
        typer.secho(
            f"  {metric:<24} mean={stats['mean']:.3f}  "
            f"pass_rate={stats['pass_rate']:.0%}  (n={stats['n']})",
            fg=color,
        )
    typer.echo("=" * 62)

    if below_gate:
        failures = ", ".join(f"{m} ({mean:.3f})" for m, mean in below_gate.items())
        typer.secho(f"FAILED: mean below {gate:g} for {failures}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    typer.secho(f"PASSED: every metric mean is at least {gate:g}", fg=typer.colors.GREEN)


@app.command()
def history(
    limit: int = typer.Option(10, help="How many recent runs to show"),
    db: str = typer.Option("evalforge.db"),
):
    """List recent evaluation runs."""
    runs = EvalStore(db).get_runs(limit)
    if not runs:
        typer.echo("No runs yet. Try: evalforge evaluate golden_datasets/v1_basic.json")
        raise typer.Exit()
    for r in runs:
        typer.echo(
            f"{r['timestamp'][:19]}  {r['run_id']}  "
            f"config={r['config_name']:<12} cases={r['result_count']}"
        )


@app.command()
def compare(
    run_a: str = typer.Argument(...),
    run_b: str = typer.Argument(...),
    db: str = typer.Option("evalforge.db"),
):
    """Compare two runs with a paired bootstrap significance test."""
    store = EvalStore(db)
    try:
        result = compare_runs(store, run_a, run_b)
    except ValueError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1) from e
    typer.echo("\n" + format_table(result) + "\n")


@app.command()
def diagnose_run(
    run_id: str = typer.Argument(...),
    db: str = typer.Option("evalforge.db"),
):
    """Suggest root causes for a run's failures."""
    run = EvalStore(db).get_run(run_id)
    if run is None:
        typer.secho(f"run {run_id} not found", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    for f in diagnose(run["summary"]):
        typer.secho("- " + f["cause"], fg=typer.colors.YELLOW)
        typer.echo("    fix: " + f["suggested_fix"])


@app.command()
def metrics():
    """List available metrics (marking which run offline)."""
    offline = set(heuristic_metrics())
    typer.echo("Available metrics:\n")
    for m in list_metrics():
        tag = "offline " if m in offline else "LLM key "
        color = typer.colors.GREEN if m in offline else typer.colors.BLUE
        typer.secho(f"  [{tag}] {m}", fg=color)


@dataset_app.command("diff")
def dataset_diff_cmd(
    old: str = typer.Argument(...),
    new: str = typer.Argument(...),
):
    """Show what changed between two dataset versions."""
    d = dataset_diff(load_dataset(old), load_dataset(new))
    typer.echo(json.dumps(d, indent=2))


if __name__ == "__main__":
    app()
