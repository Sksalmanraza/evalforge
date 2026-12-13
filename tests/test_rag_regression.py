"""LLM-judged RAG regression tests.

These are the tests that gate on the *real* semantic metrics (faithfulness,
answer relevancy). They cost money and need a judge, so the whole module skips
cleanly when there's no OPENAI_API_KEY -- which is why the offline suite exists
as the always-on gate. In CI these run only on PRs where the secret is present.
"""

import os

import pytest

from evalforge.core.models import EvalTestCase

HAS_KEY = bool(os.getenv("OPENAI_API_KEY"))
pytestmark = pytest.mark.skipif(not HAS_KEY, reason="needs OPENAI_API_KEY")


@pytest.fixture
def golden():
    return EvalTestCase(
        input="What is the refund window?",
        actual_output="Customers can request a full refund within 30 days.",
        retrieval_context=["Refunds are available within 30 days of purchase."],
        expected_output="30 days.",
    )


def test_faithfulness_passes_on_grounded_answer(golden):
    from evalforge.metrics.builtin import DeepEvalMetric

    result = DeepEvalMetric("faithfulness", threshold=0.7).evaluate(golden)
    assert result.passed, result.reason


def test_answer_relevancy_passes(golden):
    from evalforge.metrics.builtin import DeepEvalMetric

    result = DeepEvalMetric("answer_relevancy", threshold=0.7).evaluate(golden)
    assert result.passed, result.reason
