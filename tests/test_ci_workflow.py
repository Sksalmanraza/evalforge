"""The CI workflow is easy to break silently, so check the parts that matter."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _job_commands(job_name):
    workflow = yaml.safe_load((ROOT / ".github/workflows/eval-ci.yml").read_text(encoding="utf-8"))
    return [step["run"] for step in workflow["jobs"][job_name]["steps"] if "run" in step]


def test_rag_regression_job_installs_the_llm_extra():
    assert 'pip install -e ".[dev,llm]"' in _job_commands("rag-regression")


def test_offline_gate_does_not_install_the_llm_extra():
    # this job proves the core works without DeepEval
    assert 'pip install -e ".[dev]"' in _job_commands("test")
