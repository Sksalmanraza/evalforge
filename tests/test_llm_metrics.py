"""LLM metric adapters, tested without a key or a network call.

These prove our side of the contract: the right DeepEval class is built, the test
case is passed through, and the verdict comes back as a MetricResult. They do NOT
prove the judge's scores are any good -- test_rag_regression.py does that, live.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
from typer.testing import CliRunner

from evalforge.cli import app
from evalforge.core.models import EvalTestCase
from evalforge.metrics import build_metric, heuristic_metrics, list_metrics

DEEPEVAL_CLASSES = {
    "faithfulness": "FaithfulnessMetric",
    "answer_relevancy": "AnswerRelevancyMetric",
    "contextual_precision": "ContextualPrecisionMetric",
    "contextual_recall": "ContextualRecallMetric",
    "contextual_relevancy": "ContextualRelevancyMetric",
    "citation_quality": "GEval",
    "completeness": "GEval",
    "tone_appropriateness": "GEval",
    "safety_compliance": "GEval",
}

CASE = EvalTestCase(
    input="What is the refund window?",
    actual_output="30 days.",
    retrieval_context=["Refunds within 30 days."],
    expected_output="30 days.",
)


def test_every_llm_metric_is_covered_here():
    assert set(DEEPEVAL_CLASSES) == set(list_metrics()) - set(heuristic_metrics())


@pytest.fixture
def fake_deepeval(monkeypatch):
    """A stand-in library that records calls. Set `.score` to choose the verdict."""
    state = SimpleNamespace(score=0.9, error=None, built=[], measured=[])

    def make(class_name):
        class FakeMetric:
            def __init__(self, **kwargs):
                state.built.append((class_name, kwargs))

            def measure(self, tc):
                if state.error:
                    raise state.error
                state.measured.append(tc)
                self.score, self.reason = state.score, "because"
        return FakeMetric

    metrics = ModuleType("deepeval.metrics")
    for class_name in set(DEEPEVAL_CLASSES.values()):
        setattr(metrics, class_name, make(class_name))
    test_case = ModuleType("deepeval.test_case")
    test_case.LLMTestCase = lambda **kwargs: SimpleNamespace(**kwargs)
    test_case.SingleTurnParams = SimpleNamespace(
        INPUT="input", ACTUAL_OUTPUT="actual_output",
        RETRIEVAL_CONTEXT="retrieval_context", EXPECTED_OUTPUT="expected_output")
    package = ModuleType("deepeval")
    package.metrics, package.test_case = metrics, test_case
    for name, module in [("deepeval", package), ("deepeval.metrics", metrics),
                         ("deepeval.test_case", test_case)]:
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-real")
    return state


@pytest.mark.parametrize("name,class_name", DEEPEVAL_CLASSES.items())
def test_adapter_calls_the_right_judge_and_returns_its_verdict(fake_deepeval, name, class_name):
    result = build_metric(name, threshold=0.8).evaluate(CASE)

    built_class, kwargs = fake_deepeval.built[0]
    assert built_class == class_name
    assert kwargs["threshold"] == 0.8
    sent = fake_deepeval.measured[0]
    assert sent.input == CASE.input
    assert sent.actual_output == CASE.actual_output
    assert sent.retrieval_context == CASE.retrieval_context
    assert sent.expected_output == CASE.expected_output
    assert (result.metric_name, result.score, result.passed, result.reason, result.cost) == (
        name, 0.9, True, "because", "llm")


def test_low_judge_score_fails_the_case(fake_deepeval):
    fake_deepeval.score = 0.2
    assert build_metric("faithfulness").evaluate(CASE).passed is False


def test_missing_library_gives_install_instructions(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-real")
    monkeypatch.setitem(sys.modules, "deepeval", None)   # makes the import fail
    monkeypatch.setitem(sys.modules, "deepeval.metrics", None)
    for name in ("faithfulness", "completeness"):
        with pytest.raises(RuntimeError, match=r"evalforge\[llm\]"):
            build_metric(name).evaluate(CASE)


def test_judge_api_failure_is_not_reported_as_a_low_score(fake_deepeval, tmp_path):
    fake_deepeval.error = ConnectionError("judge unreachable")
    dataset = tmp_path / "d.json"
    dataset.write_text(f"[{CASE.model_dump_json()}]", encoding="utf-8")
    result = CliRunner().invoke(app, ["evaluate", str(dataset), "--metrics", "faithfulness",
                                      "--db", str(tmp_path / "t.db")])
    assert result.exit_code == 2
    assert "judge unreachable" in result.output


@pytest.mark.parametrize("name,class_name", DEEPEVAL_CLASSES.items())
def test_adapter_fits_the_real_deepeval(monkeypatch, name, class_name):
    """Catches DeepEval renaming things. Only the judge call itself is replaced."""
    metrics = pytest.importorskip("deepeval.metrics", reason="needs the llm extra")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-real")

    def measure(self, tc, *args, **kwargs):
        self.score, self.reason = 0.9, "because"

    monkeypatch.setattr(getattr(metrics, class_name), "measure", measure)
    assert build_metric(name).evaluate(CASE).score == 0.9
