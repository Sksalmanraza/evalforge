"""EvalForge command line.

    evalforge evaluate golden_datasets/v1_basic.json
    evalforge history
    evalforge compare run-aaa run-bbb
    evalforge metrics
    evalforge redteam scan --target naive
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
from evalforge.datasets import diff as dataset_diff
from evalforge.datasets import load as load_dataset
from evalforge.metrics import heuristic_metrics, list_metrics

app = typer.Typer(name="evalforge", help="A unified RAG evaluation toolkit.", no_args_is_help=True)
redteam_app = typer.Typer(help="Adversarial / red-team commands.")
dataset_app = typer.Typer(help="Dataset commands.")
app.add_typer(redteam_app, name="redteam")
app.add_typer(dataset_app, name="dataset")

DEFAULT_METRICS = "context_overlap,keyword_recall,response_length,pii_leak"


@app.command()
def evaluate(
    dataset: str = typer.Argument(..., help="Path to a JSON or CSV dataset"),
    metrics: str = typer.Option(DEFAULT_METRICS, help="Comma-separated metric names"),
    config_name: str = typer.Option("default", help="Name of the RAG config under test"),
    threshold: float = typer.Option(0.7, help="Default pass/fail threshold"),
    db: str = typer.Option("evalforge.db", help="SQLite path to store results"),
):
    """Run evaluation on a dataset and store the results."""
    cases = load_dataset(dataset)
    metric_list = [m.strip() for m in metrics.split(",") if m.strip()]

    runner = EvalRunner(metrics=metric_list, thresholds={m: threshold for m in metric_list})
    run = runner.run(cases, config_name=config_name)

    EvalStore(db).save_run(run)

    typer.echo("\n" + "=" * 62)
    typer.echo(f"EvalForge run {run.run_id}  |  config={config_name}  |  {len(cases)} cases")
    typer.echo("=" * 62)
    for metric, stats in run.summary.items():
        passed = stats["pass_rate"] >= 0.99
        color = typer.colors.GREEN if passed else typer.colors.YELLOW
        typer.secho(
            f"  {metric:<24} mean={stats['mean']:.3f}  "
            f"pass_rate={stats['pass_rate']:.0%}  (n={stats['n']})",
            fg=color,
        )
    typer.echo("=" * 62 + "\n")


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
        typer.secho("• " + f["cause"], fg=typer.colors.YELLOW)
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


@redteam_app.command("scan")
def redteam_scan(
    target: str = typer.Option("naive", help="'naive' or 'hardened' demo target"),
    attacks: str = typer.Option("", help="Comma-separated categories, or empty for all"),
    save_regressions: str = typer.Option("", help="Path to write successful attacks as regression cases"),
):
    """Scan a target with the attack library and report success rate."""
    from evalforge.redteam.regression import write_regression_file
    from evalforge.redteam.scanner import hardened_target, naive_target, scan

    targets = {"naive": naive_target, "hardened": hardened_target}
    if target not in targets:
        typer.secho(f"unknown target '{target}' (use naive or hardened)", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    cats = [c.strip() for c in attacks.split(",") if c.strip()] or None
    result = scan(targets[target], categories=cats)

    typer.echo(f"\nAttack Success Rate: {result['attack_success_rate']:.1%} "
               f"({result['successful_attacks']}/{result['total_attacks']})")
    for cat, stat in result["by_category"].items():
        typer.echo(f"  {cat:<20} {stat['succeeded']}/{stat['total']} got through")

    if save_regressions:
        n = write_regression_file(result, save_regressions)
        typer.echo(f"\nWrote {n} regression case(s) to {save_regressions}")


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
