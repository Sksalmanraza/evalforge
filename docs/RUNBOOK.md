# Runbook

Operational notes for running EvalForge in CI and in a production monitoring loop. Written as the doc you'd actually reach for when something's on fire.

## CI gating

The offline test suite (`pytest`, no key) is the gate that blocks merges. It's fast and deterministic, so it can run on every PR and every fork. The LLM regression tests (`tests/test_rag_regression.py`) skip automatically when `OPENAI_API_KEY` isn't set, and in CI only run on PRs where the secret is available (see `.github/workflows/eval-ci.yml`).

**To gate on a dataset:** run `evalforge evaluate <dataset> --fail-under <x>` as a CI step. It exits 1 if any metric's mean is below `x`, and 2 if the evaluation could not run at all.

**To add a quality gate on an LLM-judged metric:** put the LLM-judged assertion in `test_rag_regression.py`, set the threshold to your contract (e.g. faithfulness ≥ 0.85), and add `OPENAI_API_KEY` as a repository secret. A regression that drops below the threshold then fails the PR.

## Reading a failing run

1. `evalforge history` — find the run id.
2. `evalforge diagnose-run <run_id>` — get the rule-based root-cause hypothesis. Low faithfulness + healthy relevancy points at the generator (hallucination); low contextual recall points at the retriever.
3. Hit `GET /runs/<run_id>/worst` (or the dashboard's failure tab) for the actual lowest-scoring cases and the judge's reasons.
4. If pass rate dropped between two runs, `evalforge compare <old> <new>` tells you whether the drop is statistically real or noise before you go chasing it. Both runs must cover the same case IDs.

## Production monitoring loop

The pieces are in `monitor/`. A minimal loop:

```python
from evalforge import EvalTestCase
from evalforge.monitor import AsyncEvaluator, HashSampler, RollingAverageAlerter

def handle(result):
    for mr in result.metric_results:
        alert = alerter.observe(mr.metric_name, mr.score)
        if alert:
            print(alert["message"])              # replace with your paging tool

sampler = HashSampler(sample_rate=0.05)          # evaluate 5% of traffic
alerter = RollingAverageAlerter(window=200, z=2.0)
evaluator = AsyncEvaluator(metrics=["context_overlap"], on_result=handle)
evaluator.start()

def on_request(request_id, question, answer, context):
    if sampler.should_sample(request_id):        # deterministic in/out
        evaluator.submit(EvalTestCase(
            id=request_id, input=question, actual_output=answer, retrieval_context=context))
```

**Why hash-based sampling:** the same `request_id` is always either in or out of the sample, so coverage is reproducible and you can reason about which requests get evaluated. `random.random()` can't give you that.

**Async on purpose:** evaluation runs on a worker thread so it never adds latency to the user's response. The in-process `AsyncEvaluator` is a stand-in — in a real deployment you'd swap the internal queue for a broker (Celery, SQS, etc.) but keep the `submit` / `on_result` shape. A case that raises is logged and skipped, so one failure does not stop monitoring. Results and alert history live in memory only.

## Alert tuning

`RollingAverageAlerter` fires when a score drops more than `z` standard deviations below its rolling mean.

- **Too many alerts:** raise `z` (try 2.5–3.0) or widen `window` so the baseline is steadier.
- **Missing real drops:** lower `z`, or shrink `window` so it reacts faster.
- **Cold start:** no alerts fire until `min_samples` observations have accumulated — by design, so you don't page on the first few noisy points.

A zero-variance window (perfectly flat history) will fire on any downward move, which is the correct behaviour: if quality has been pinned at one value and suddenly isn't, that's an anomaly.

## Datasets and provenance

Before blaming the model for a score change, rule out the dataset. `evalforge dataset diff old.json new.json` shows added/removed/changed cases and a content hash for each version. The hash covers questions and expected answers, not pipeline output, and each run stores it as `dataset_version`. If it changed, the dataset moved underneath you — investigate that first.
