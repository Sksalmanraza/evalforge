from evalforge.core.runner import EvalRunner, summarize
from evalforge.core.store import EvalStore


def test_runner_produces_result_per_case(basic_dataset):
    runner = EvalRunner(metrics=["context_overlap", "response_length"])
    run = runner.run(basic_dataset, config_name="test")
    assert len(run.results) == len(basic_dataset)
    for r in run.results:
        assert len(r.metric_results) == 2


def test_summary_has_expected_shape(basic_dataset):
    runner = EvalRunner(metrics=["context_overlap"])
    run = runner.run(basic_dataset)
    s = run.summary["context_overlap"]
    assert set(s) == {"mean", "min", "max", "pass_rate", "n"}
    assert s["n"] == len(basic_dataset)
    assert 0.0 <= s["mean"] <= 1.0


def test_store_roundtrip(tmp_path, basic_dataset):
    db = tmp_path / "test.db"
    runner = EvalRunner(metrics=["context_overlap", "citation_format"])
    run = runner.run(basic_dataset, config_name="roundtrip")

    store = EvalStore(str(db))
    store.save_run(run)

    fetched = store.get_run(run.run_id)
    assert fetched is not None
    assert fetched["config_name"] == "roundtrip"
    assert fetched["result_count"] == len(basic_dataset)
    # two metrics x N cases
    assert len(fetched["results"]) == 2 * len(basic_dataset)


def test_store_worst_cases_are_failures(tmp_path, basic_dataset):
    db = tmp_path / "test.db"
    runner = EvalRunner(metrics=["context_overlap"], thresholds={"context_overlap": 0.9})
    run = runner.run(basic_dataset)
    store = EvalStore(str(db))
    store.save_run(run)
    worst = store.worst_cases(run.run_id, limit=5)
    for w in worst:
        assert w["score"] < w["threshold"]


def test_summarize_direct():
    from evalforge.core.models import EvalResult, MetricResult
    results = [
        EvalResult(test_case_id="a", run_id="r", metric_results=[
            MetricResult(metric_name="m", score=0.8, threshold=0.7, passed=True)]),
        EvalResult(test_case_id="b", run_id="r", metric_results=[
            MetricResult(metric_name="m", score=0.4, threshold=0.7, passed=False)]),
    ]
    s = summarize(results)
    assert s["m"]["mean"] == 0.6
    assert s["m"]["pass_rate"] == 0.5
