# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

EvalForge is a RAG evaluation toolkit (Python >= 3.11): score a golden dataset, compare runs statistically, diagnose failures, gate CI, sample production traffic. It is a public portfolio project: README claims and counts must match the code exactly, and unfinished features belong in the README Roadmap. `docs/ARCHITECTURE.md` explains the design rationale, `docs/METRICS_GUIDE.md` covers which metric to use when, and `docs/RUNBOOK.md` covers CI gating and monitoring.

## Commands

```bash
pip install -e ".[dev]"            # pytest + ruff; other extras: llm (deepeval), dashboard (streamlit, pandas, requests)

pytest                             # offline suite, no API key needed; this is the CI merge gate
pytest tests/test_stats.py         # one file
pytest tests/test_stats.py -k name # one test
ruff check evalforge/              # lint, same scope as CI

evalforge evaluate golden_datasets/v1_basic.json [--metrics a,b] [--config-name X] [--threshold 0.7] [--fail-under X] [--db path]
evalforge history
evalforge compare <run_a> <run_b>
evalforge diagnose-run <run_id>
evalforge dataset diff old.json new.json

uvicorn evalforge.api.server:app --reload   # API on :8000
streamlit run dashboard/app.py              # needs the API running; URL is hardcoded to localhost:8000
```

The `Makefile` wraps most of these, but `make clean` relies on Unix `rm`/`find`.

`tests/test_rag_regression.py` is the only LLM-judged test file. It skips without `OPENAI_API_KEY`. `tests/test_llm_metrics.py` covers the adapters with a fake DeepEval, plus a check against the real library that skips unless the `llm` extra is installed; the `rag-regression` CI job installs it.

## Architecture

Flow: `datasets.load()` → `list[EvalTestCase]` → `EvalRunner.run()` → `EvalRun` → `EvalStore.save_run()` (SQLite) → read by the CLI, `comparison/`, and the FastAPI layer. The dashboard only talks to the API, never to the DB.

**Metric interface.** Every metric, regex or LLM judge, subclasses `Metric` (`core/metric_base.py`) and implements `score(tc) -> (float, reason)`. The base `evaluate()` clamps to 0..1 and applies the threshold. The runner never branches on metric type, so keep it that way. Higher is always better: `pii_leak` = 1.0 means clean, and `refusal` = 1.0 means it did not refuse.

**Registry.** `metrics/__init__.py` maps names to instances, and the runner and CLI only pass strings:
- New heuristic: add the class to `_HEURISTIC`.
- New GEval rubric: add to `_RUBRICS` in `custom_geval.py`; it registers automatically.
- New DeepEval metric: add to `_DEEPEVAL_METRICS` in `builtin.py` and to the hardcoded list in `list_metrics()`.
- Any new LLM metric also goes in `DEEPEVAL_CLASSES` in `tests/test_llm_metrics.py`.
- `CompositeMetric` is not in the registry, so it is usable from Python only.

**Offline-first constraint.** Core install, tests, stats, and monitor must work with no API key and no optional dependencies. Inside the `evalforge` package, import `deepeval` and similar libraries within functions, never at module top level, and call `_require_key()` first. Statistics are deliberately pure stdlib (no numpy/scipy), and the bootstrap is seeded for determinism.

**Store.** All SQL lives in `EvalStore`. `eval_results` has one row per (case, metric). The API always opens `evalforge.db` in the current directory (`get_store()`), so runs saved with a different `--db` don't appear in the API or dashboard.

**Exit codes.** `evaluate` returns 0 when every metric's mean meets the gate, 1 when one is below it, and 2 when the evaluation could not run. Keep 1 and 2 distinct, because CI relies on it.

## Gotchas

- EvalForge scores the `actual_output` already in the dataset; it does not run a pipeline. `configs/*.yaml` are documentation only and no code loads them. `--config-name` is just a label.
- `compare` joins scores on `test_case_id` and raises if the runs cover different cases. Missing IDs are hashed from `input` (`stable_case_id` in `core/models.py`), so cases that share an input need explicit IDs; the loader rejects duplicates.
- `--threshold` decides per-case pass/fail. `--fail-under` only overrides the gate on metric means.
- `evaluate golden_datasets/v1_basic.json` exits 1 at the default threshold by design: `tc-005` is deliberately wrong.
- `content_hash()` covers only `input` and `expected_output`, since the rest is pipeline output. It is stored as the run's `dataset_version`.
- Read and write dataset files with an explicit UTF-8 encoding. The Windows default would change the hashed IDs.
