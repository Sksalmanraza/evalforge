"""`evalforge evaluate` as a CI gate: 0 = pass, 1 = below threshold, 2 = couldn't run."""

import json

import pytest
from typer.testing import CliRunner

from evalforge.cli import app
from evalforge.core.store import EvalStore


@pytest.fixture
def evaluate(tmp_path):
    """Run `evaluate` on two cases whose keyword_recall scores are 1.0 and 0.5."""
    db = str(tmp_path / "t.db")

    def run(*args, cases=None):
        path = tmp_path / "d.json"
        path.write_text(json.dumps(cases if cases is not None else [
            {"input": "q1", "actual_output": "red blue", "expected_output": "red blue"},
            {"input": "q2", "actual_output": "red", "expected_output": "red blue"},
        ]), encoding="utf-8")
        result = CliRunner().invoke(
            app, ["evaluate", str(path), "--db", db, "--metrics", "keyword_recall", *args])
        return result, EvalStore(db).get_runs()

    return run


def test_exits_zero_when_mean_meets_threshold(evaluate):
    result, _ = evaluate("--threshold", "0.75")   # mean is exactly 0.75
    assert result.exit_code == 0, result.output


def test_exits_one_below_threshold_but_still_saves_the_run(evaluate):
    result, runs = evaluate("--threshold", "0.8")
    assert result.exit_code == 1
    assert "FAILED" in result.output and "keyword_recall" in result.output
    assert len(runs) == 1


def test_fail_under_relaxes_the_gate_without_changing_case_pass_rate(evaluate):
    result, runs = evaluate("--threshold", "0.8", "--fail-under", "0.6")
    assert result.exit_code == 0, result.output
    assert runs[0]["summary"]["keyword_recall"]["pass_rate"] == 0.5


def test_fail_under_tightens_the_gate(evaluate):
    result, _ = evaluate("--threshold", "0.5", "--fail-under", "0.9")
    assert result.exit_code == 1


def test_fail_under_zero_never_fails_on_scores(evaluate):
    result, _ = evaluate("--threshold", "1.0", "--fail-under", "0")
    assert result.exit_code == 0, result.output


def test_one_bad_metric_fails_the_whole_run(evaluate):
    result, _ = evaluate("--metrics", "pii_leak,citation_format")
    assert result.exit_code == 1
    failure = result.output[result.output.index("FAILED"):]
    assert "citation_format" in failure and "pii_leak" not in failure


def test_run_records_which_dataset_version_it_scored(evaluate):
    case = {"input": "q", "actual_output": "a", "expected_output": "a"}
    evaluate(cases=[case])
    evaluate(cases=[case | {"actual_output": "other config's answer"}])
    _, runs = evaluate(cases=[case | {"expected_output": "b"}])
    edited, same_goldens, original = [r["dataset_version"] for r in runs]
    assert original == same_goldens != edited


def test_empty_dataset_cannot_pass(evaluate):
    result, runs = evaluate(cases=[])
    assert result.exit_code == 2
    assert runs == []


def test_unknown_metric_is_a_clean_error(evaluate):
    result, _ = evaluate("--metrics", "nope")
    assert result.exit_code == 2
    assert "unknown metric" in result.output


def test_missing_dataset_is_a_clean_error(tmp_path):
    result = CliRunner().invoke(app, ["evaluate", str(tmp_path / "missing.json")])
    assert result.exit_code == 2
    assert "missing.json" in result.output


@pytest.mark.parametrize("metric", ["faithfulness", "completeness"])
def test_llm_metric_without_key_is_a_clean_error(evaluate, monkeypatch, metric):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result, runs = evaluate("--metrics", metric)
    assert result.exit_code == 2
    assert "OPENAI_API_KEY" in result.output
    assert runs == []
