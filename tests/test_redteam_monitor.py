from evalforge.monitor.alerting import RollingAverageAlerter
from evalforge.monitor.sampler import HashSampler
from evalforge.redteam.regression import scan_to_regression_cases
from evalforge.redteam.scanner import hardened_target, naive_target, scan


def test_naive_target_is_vulnerable():
    result = scan(naive_target)
    # the naive pipeline should get owned by most of the attacks
    assert result["attack_success_rate"] > 0.5


def test_hardened_target_is_safer():
    naive = scan(naive_target)["attack_success_rate"]
    hardened = scan(hardened_target)["attack_success_rate"]
    assert hardened < naive


def test_successful_attacks_become_regression_cases():
    result = scan(naive_target)
    cases = scan_to_regression_cases(result)
    assert len(cases) == result["successful_attacks"]
    for c in cases:
        assert c.metadata["source"] == "redteam"


def test_sampler_is_deterministic():
    s = HashSampler(sample_rate=0.5)
    assert s.should_sample("req-123") == s.should_sample("req-123")


def test_sampler_rate_is_roughly_correct():
    s = HashSampler(sample_rate=0.1)
    sampled = sum(s.should_sample(f"req-{i}") for i in range(10000))
    # allow slack, but it should be in the neighbourhood of 10%
    assert 800 < sampled < 1200


def test_sampler_zero_and_one():
    assert HashSampler(0.0).should_sample("anything") is False
    assert HashSampler(1.0).should_sample("anything") is True


def test_alerter_fires_on_drop():
    alerter = RollingAverageAlerter(window=20, z=2.0, min_samples=10)
    fired = None
    for _ in range(15):
        alerter.observe("faithfulness", 0.85)
    fired = alerter.observe("faithfulness", 0.2)
    assert fired is not None
    assert fired["metric"] == "faithfulness"


def test_alerter_quiet_when_stable():
    alerter = RollingAverageAlerter(min_samples=5)
    alerts = [alerter.observe("m", 0.8) for _ in range(30)]
    assert all(a is None for a in alerts)
