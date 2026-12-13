"""REST API over the eval store.

Read-only endpoints for the dashboard and any external integration, plus a
/compare endpoint that reuses the same A/B logic the CLI uses. Deliberately thin
-- the API is a window onto the store, not a place where business logic lives.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from evalforge.comparison.ab_test import RunNotFoundError, compare_runs
from evalforge.comparison.diagnosis import diagnose
from evalforge.core.store import EvalStore

app = FastAPI(title="EvalForge API", version="1.0.0")


def get_store() -> EvalStore:
    # one place to swap the DB path / connection strategy later
    return EvalStore()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/runs")
def list_runs(limit: int = 20):
    return get_store().get_runs(limit)


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    run = get_store().get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    return run


@app.get("/runs/{run_id}/worst")
def worst_cases(run_id: str, limit: int = 10):
    return get_store().worst_cases(run_id, limit)


@app.get("/runs/{run_id}/diagnosis")
def run_diagnosis(run_id: str):
    run = get_store().get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    return {"findings": diagnose(run["summary"])}


@app.get("/scores/trend")
def score_trend(metric: str, config: str | None = None):
    return get_store().get_scores_over_time(metric, config)


@app.get("/compare/{run_a}/{run_b}")
def compare(run_a: str, run_b: str):
    try:
        return compare_runs(get_store(), run_a, run_b)
    except RunNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:   # both runs exist but can't be paired
        raise HTTPException(status_code=409, detail=str(e)) from e
