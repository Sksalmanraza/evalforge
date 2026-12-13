import pytest

from evalforge.comparison.diagnosis import diagnose
from evalforge.comparison.stats import paired_bootstrap


def test_bootstrap_detects_clear_improvement():
    a = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    b = [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]
    res = paired_bootstrap(a, b, n_resamples=2000)
    assert res["delta"] == pytest.approx(0.4, abs=1e-6)
    assert res["significant"] is True
    assert res["p_value"] < 0.05


def test_bootstrap_no_difference_not_significant():
    xs = [0.6, 0.7, 0.65, 0.55, 0.6, 0.7, 0.62, 0.58]
    res = paired_bootstrap(xs, xs, n_resamples=2000)
    assert res["delta"] == pytest.approx(0.0, abs=1e-6)
    assert res["significant"] is False


def test_bootstrap_is_deterministic_with_seed():
    a = [0.4, 0.6, 0.5, 0.7, 0.3]
    b = [0.5, 0.7, 0.6, 0.8, 0.4]
    r1 = paired_bootstrap(a, b, seed=99)
    r2 = paired_bootstrap(a, b, seed=99)
    assert r1 == r2


def test_bootstrap_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        paired_bootstrap([0.1, 0.2], [0.1])


def test_diagnose_flags_hallucination_pattern():
    summary = {
        "faithfulness": {"mean": 0.4},
        "answer_relevancy": {"mean": 0.85},
    }
    findings = diagnose(summary)
    assert any("hallucination" in f["cause"].lower() for f in findings)


def test_diagnose_healthy_returns_no_pattern():
    summary = {"faithfulness": {"mean": 0.9}, "answer_relevancy": {"mean": 0.9}}
    findings = diagnose(summary)
    assert any("no obvious" in f["cause"].lower() for f in findings)
