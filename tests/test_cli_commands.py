import json

import pytest
from typer.testing import CliRunner

from evalforge.cli import app


def run(*args):
    return CliRunner().invoke(app, list(args))


def test_redteam_command_is_gone():
    # on the roadmap; it must not be advertised or runnable until it works properly
    assert "redteam" not in run("--help").output
    assert run("redteam", "scan").exit_code != 0


def test_evaluate_then_history_then_diagnose(tmp_path):
    db = str(tmp_path / "t.db")
    dataset = tmp_path / "d.json"
    dataset.write_text(json.dumps([
        {"input": "q", "actual_output": "mail jane@example.com now", "retrieval_context": ["x"]},
    ]), encoding="utf-8")
    run("evaluate", str(dataset), "--db", db, "--metrics", "pii_leak", "--config-name", "leaky")

    history = run("history", "--db", db)
    assert "config=leaky" in history.output
    run_id = next(word for word in history.output.split() if word.startswith("run-"))

    diagnosis = run("diagnose-run", run_id, "--db", db)
    assert diagnosis.exit_code == 0
    assert "PII" in diagnosis.output


def test_diagnose_unknown_run_exits_one(tmp_path):
    assert run("diagnose-run", "nope", "--db", str(tmp_path / "t.db")).exit_code == 1


def test_metrics_marks_offline_and_llm():
    lines = run("metrics").output.splitlines()
    assert any("offline" in line and "context_overlap" in line for line in lines)
    assert any("LLM key" in line and "faithfulness" in line for line in lines)


@pytest.mark.parametrize("field,value", [("actual_output", "new"), ("retrieval_context", ["new"])])
def test_dataset_diff_reports_changes(tmp_path, field, value):
    case = {"id": "c1", "input": "q", "actual_output": "a", "retrieval_context": ["x"]}
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text(json.dumps([case]), encoding="utf-8")
    new.write_text(json.dumps([case | {field: value}, {"id": "c2", "input": "q2",
                               "actual_output": "a"}]), encoding="utf-8")
    diff = json.loads(run("dataset", "diff", str(old), str(new)).output)
    assert diff["added"] == ["c2"]
    assert diff["changed"] == ["c1"]
    assert diff["old_hash"] != diff["new_hash"]
