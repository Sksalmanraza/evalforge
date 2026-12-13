# Architecture

This is the "why it's shaped this way" document. If you just want to run things, the README is enough.

## The core idea: one metric interface

The single most important decision in EvalForge is that **every metric implements the same interface**, whether it's a regex that runs in microseconds or a GPT-4o judge that costs a few cents and takes a few seconds:

```python
class Metric:
    name: str
    cost: str  # "heuristic" or "llm"
    def score(self, tc: EvalTestCase) -> tuple[float, str | None]: ...
```

`evaluate()` on the base class wraps `score()`, clamps the value to `[0, 1]`, applies the threshold, and produces a `MetricResult`. Because of this, the runner never branches on metric type. Adding a new metric — offline or LLM — is writing one class. Adding a new *backend* (say, RAGAS instead of DeepEval) is writing one adapter that conforms to the same interface. This is what keeps the offline and LLM paths from turning into two parallel codebases.

## Data flow

```
dataset (json/csv)
      │  loader.load()
      ▼
list[EvalTestCase]
      │  EvalRunner.run()  ── resolves metric names via the registry
      ▼
EvalRun { results: [EvalResult], summary: {metric: {mean, pass_rate, ...}} }
      │  EvalStore.save_run()
      ▼
SQLite (eval_runs + eval_results)
      │
      ├── FastAPI  ── read endpoints ── Streamlit dashboard
      ├── comparison.compare_runs()  ── paired bootstrap
      └── comparison.diagnose()      ── rule-based root cause
```

## Why these choices

**Offline-first.** LLM judges are non-deterministic and cost money. If the only way to run the tool is to pay OpenAI, most people never run it — including the reviewer looking at this repo. So the heuristic metrics, stats, red-team scanner, sampler, and alerter are all pure-stdlib and deterministic. The LLM metrics are a strict addition, gated behind `OPENAI_API_KEY`, imported lazily so the package works whether or not `deepeval` is installed.

**SQLite, not a service.** The whole point of storing results is trend and comparison queries, and those are trivial SQL. SQLite means zero setup and the DB is a single file you can inspect with any tool. The store's schema (one row per run, one row per case-metric score) is deliberately denormalised toward the read patterns — pulling "every faithfulness score for config X" is one indexed SELECT.

**Pure-Python statistics.** The paired bootstrap is ~30 lines of `random` + `statistics`, no numpy/scipy. Partly to keep the dependency footprint small, partly because the method is more legible when you can read it. A paired bootstrap (not a t-test) because the two configs are scored on the *same* cases, and eval-score distributions are rarely normal.

**Red-team target as a plain callable.** A target is just `(prompt, context) -> response`. That's the minimum coupling: it can be your real pipeline, a mock, or one of the built-in demo targets, and the scanner works in CI with no model attached. Each attack owns its own success predicate, so "did this attack win?" is a local, offline decision.

**Lazy imports for anything heavy.** `deepeval`, `ragas`, `streamlit`, `pandas` are all imported inside functions, never at module top level. This is why `import evalforge` works in a bare environment and why the offline test suite has no optional dependencies.

## Module responsibilities

- `core/` — models, runner, store. No metric logic lives here; the runner only orchestrates.
- `metrics/` — every metric plus the registry that maps names to instances. The registry is the only place that knows the full catalogue.
- `datasets/` — I/O and provenance (loading, hashing, diffing, synthetic generation).
- `comparison/` — statistics, A/B, and diagnosis. Reads from the store, computes, returns plain dicts.
- `redteam/` — attacks, scanner, and the attack→regression bridge.
- `monitor/` — the production-shaped patterns: sampling, async eval, alerting.
- `api/` — a thin read layer. No business logic; it calls the same functions the CLI does.
- `dashboard/` — presentation only; talks to the API.

## Extension points

- **New metric:** subclass `Metric`, register it in `metrics/__init__.py`.
- **New LLM backend:** write an adapter like `DeepEvalMetric` that conforms to `Metric`.
- **PostgreSQL:** `EvalStore` isolates all SQL; swapping the connection and dialect is the only change needed to scale past a single file.
- **Real monitoring:** `AsyncEvaluator` is an in-process stand-in for a queue + worker. The interface (`submit`, `on_result`) is what you'd keep when moving to a real broker.
