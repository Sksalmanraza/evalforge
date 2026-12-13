import threading

from evalforge.core.models import EvalTestCase
from evalforge.monitor import AsyncEvaluator, HashSampler, RollingAverageAlerter


def test_sampler_is_deterministic():
    # two separate instances must agree, e.g. across servers or restarts
    keys = [f"req-{i}" for i in range(200)]
    first = [HashSampler(sample_rate=0.5).should_sample(k) for k in keys]
    second = [HashSampler(sample_rate=0.5).should_sample(k) for k in keys]
    assert first == second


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
    for _ in range(15):
        alerter.observe("faithfulness", 0.85)
    fired = alerter.observe("faithfulness", 0.2)
    assert fired is not None
    assert fired["metric"] == "faithfulness"


def test_alerter_quiet_when_stable():
    alerter = RollingAverageAlerter(min_samples=5)
    alerts = [alerter.observe("m", 0.8) for _ in range(30)]
    assert all(a is None for a in alerts)


def _case(case_id):
    return EvalTestCase(id=case_id, input="q", actual_output="30 days",
                        retrieval_context=["30 days"])


def _drain(evaluator):
    """join() with a deadline, so a dead worker fails the test instead of hanging it."""
    waiter = threading.Thread(target=evaluator.join, daemon=True)
    waiter.start()
    waiter.join(timeout=5)
    assert not waiter.is_alive(), "queue never drained: the worker died"


def test_async_evaluator_scores_off_the_calling_thread():
    seen = []
    evaluator = AsyncEvaluator(
        ["context_overlap"],
        on_result=lambda r: seen.append((r.test_case_id, r.passed, threading.get_ident())))
    evaluator.start()
    for i in range(3):
        evaluator.submit(_case(f"c{i}"))
    _drain(evaluator)
    evaluator.stop()
    assert [(cid, ok) for cid, ok, _ in seen] == [("c0", True), ("c1", True), ("c2", True)]
    assert all(thread != threading.get_ident() for *_, thread in seen)


def test_async_evaluator_survives_a_failing_case(caplog):
    seen = []

    def on_result(result):
        if result.test_case_id == "bad":
            raise RuntimeError("boom")
        seen.append(result.test_case_id)

    evaluator = AsyncEvaluator(["context_overlap"], on_result=on_result)
    evaluator.start()
    evaluator.submit(_case("bad"))
    evaluator.submit(_case("good"))
    _drain(evaluator)
    evaluator.stop()
    assert seen == ["good"]
    assert "bad" in caplog.text   # logged, not swallowed
