"""Run comparison must pair scores by case ID, never by position or sort order."""

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from evalforge.api import server
from evalforge.cli import app
from evalforge.comparison.ab_test import compare_runs, format_table
from evalforge.core.models import EvalResult, EvalRun, MetricResult
from evalforge.core.runner import summarize
from evalforge.core.store import EvalStore


def _save(store, run_id, scores, metric="m"):
    """scores: list of (case_id, score), saved in the order given."""
    results = [
        EvalResult(test_case_id=cid, run_id=run_id, metric_results=[
            MetricResult(metric_name=metric, score=s, threshold=0.5, passed=s >= 0.5)])
        for cid, s in scores
    ]
    store.save_run(EvalRun(run_id=run_id, config_name=run_id, dataset_version="v1",
                           results=results, summary=summarize(results)))


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "t.db")


@pytest.fixture
def store(db):
    return EvalStore(db)


def test_pairs_by_id_when_case_order_differs(store):
    # every case improves by exactly 0.1, so a correct pairing has a zero-width CI;
    # pairing by position would mix cases up and widen it
    _save(store, "a", [("c1", 0.1), ("c2", 0.5), ("c3", 0.8)])
    _save(store, "b", [("c3", 0.9), ("c1", 0.2), ("c2", 0.6)])
    res = compare_runs(store, "a", "b")["metrics"]["m"]
    assert res["delta"] == pytest.approx(0.1)
    assert res["ci_95"] == [0.1, 0.1]
    assert res["n"] == 3


def test_same_count_but_different_ids_is_an_error(store):
    _save(store, "a", [("c1", 0.1), ("c2", 0.5)])
    _save(store, "b", [("c1", 0.1), ("c9", 0.5)])
    with pytest.raises(ValueError, match="same test cases") as e:
        compare_runs(store, "a", "b")
    assert "c2" in str(e.value) and "c9" in str(e.value)


def test_different_case_counts_is_an_error(store):
    _save(store, "a", [("c1", 0.1), ("c2", 0.5)])
    _save(store, "b", [("c1", 0.1)])
    with pytest.raises(ValueError, match="same test cases"):
        compare_runs(store, "a", "b")


def test_repeated_case_id_in_a_run_is_an_error(store):
    _save(store, "a", [("c1", 0.1), ("c1", 0.5)])
    _save(store, "b", [("c1", 0.1), ("c1", 0.5)])
    with pytest.raises(ValueError, match="more than once"):
        compare_runs(store, "a", "b")


def test_no_shared_metric_is_an_error(store):
    _save(store, "a", [("c1", 0.1)], metric="m1")
    _save(store, "b", [("c1", 0.1)], metric="m2")
    with pytest.raises(ValueError, match="no metrics in common"):
        compare_runs(store, "a", "b")


def test_table_shows_confidence_interval_and_p_value(store):
    _save(store, "a", [("c1", 0.1), ("c2", 0.5)])
    _save(store, "b", [("c1", 0.2), ("c2", 0.6)])
    table = format_table(compare_runs(store, "a", "b"))
    assert "95% CI" in table
    assert "[+0.100, +0.100]" in table
    assert "<0.001" in table


def test_cli_compare_success_and_mismatch(store, db):
    _save(store, "a", [("c1", 0.1), ("c2", 0.5)])
    _save(store, "b", [("c1", 0.2), ("c2", 0.6)])
    _save(store, "other", [("zz", 0.2)])
    assert CliRunner().invoke(app, ["compare", "a", "b", "--db", db]).exit_code == 0
    bad = CliRunner().invoke(app, ["compare", "a", "other", "--db", db])
    assert bad.exit_code == 1
    assert "same test cases" in bad.output


def test_api_compare_status_codes(store, monkeypatch):
    _save(store, "a", [("c1", 0.1)])
    _save(store, "b", [("c1", 0.2)])
    _save(store, "other", [("zz", 0.2)])
    monkeypatch.setattr(server, "get_store", lambda: store)
    client = TestClient(server.app)
    assert client.get("/compare/a/b").status_code == 200
    assert client.get("/compare/a/missing").status_code == 404
    mismatch = client.get("/compare/a/other")
    assert mismatch.status_code == 409
    assert "same test cases" in mismatch.json()["detail"]
