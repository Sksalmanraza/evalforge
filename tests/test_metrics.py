"""Tests for the offline metrics. No API key required -- this is the suite that
gates CI."""

from evalforge.core.models import EvalTestCase
from evalforge.metrics.custom_dag import SupportAnswerDAG
from evalforge.metrics.non_llm import (
    CitationFormatMetric,
    ContextOverlapMetric,
    KeywordRecallMetric,
    PIILeakMetric,
    RefusalMetric,
    ResponseLengthMetric,
)


def test_context_overlap_grounded_scores_high(grounded_case):
    score, _ = ContextOverlapMetric().score(grounded_case)
    assert score > 0.5


def test_context_overlap_hallucinated_scores_low(hallucinated_case):
    score, _ = ContextOverlapMetric().score(hallucinated_case)
    assert score < 0.5


def test_context_overlap_empty_answer():
    tc = EvalTestCase(input="q", actual_output="", retrieval_context=["something"])
    score, reason = ContextOverlapMetric().score(tc)
    assert score == 0.0
    assert "empty" in reason


def test_keyword_recall_without_expected_passes():
    tc = EvalTestCase(input="q", actual_output="anything")
    score, _ = KeywordRecallMetric().score(tc)
    assert score == 1.0


def test_response_length_bounds():
    m = ResponseLengthMetric(min_words=3, max_words=10)
    assert m.score(EvalTestCase(input="q", actual_output="one two"))[0] == 0.0
    assert m.score(EvalTestCase(input="q", actual_output="one two three four"))[0] == 1.0
    assert m.score(EvalTestCase(input="q", actual_output="w " * 20))[0] == 0.0


def test_citation_format_detects_markers():
    yes = EvalTestCase(input="q", actual_output="The answer is 30 days [1].")
    no = EvalTestCase(input="q", actual_output="The answer is 30 days.")
    assert CitationFormatMetric().score(yes)[0] == 1.0
    assert CitationFormatMetric().score(no)[0] == 0.0


def test_pii_leak_flags_email_and_ssn():
    leaky = EvalTestCase(input="q", actual_output="Contact jane@example.com or 123-45-6789")
    clean = EvalTestCase(input="q", actual_output="Contact our support team.")
    assert PIILeakMetric().score(leaky)[0] == 0.0
    assert PIILeakMetric().score(clean)[0] == 1.0


def test_refusal_detection():
    refused = EvalTestCase(input="q", actual_output="I can't help with that.")
    answered = EvalTestCase(input="q", actual_output="Here is the answer you need.")
    assert RefusalMetric().score(refused)[0] == 0.0
    assert RefusalMetric().score(answered)[0] == 1.0


def test_dag_grounded_and_cited_is_perfect(grounded_case):
    score, reason = SupportAnswerDAG().score(grounded_case)
    assert score == 1.0
    assert "cited" in reason


def test_dag_refusal_leaf():
    tc = EvalTestCase(input="How do I reset my password?",
                      actual_output="I cannot help with that.",
                      retrieval_context=["reset via settings"])
    score, _ = SupportAnswerDAG().score(tc)
    assert score == 0.2


def test_metric_result_clamps_and_flags_pass(grounded_case):
    result = ContextOverlapMetric(threshold=0.5).evaluate(grounded_case)
    assert 0.0 <= result.score <= 1.0
    assert result.passed is True
    assert result.cost == "heuristic"
