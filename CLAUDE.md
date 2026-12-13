# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

EvalForge is a RAG evaluation toolkit (Python >= 3.11): score a golden dataset, compare runs statistically, red-team a target, gate CI, monitor production. `docs/ARCHITECTURE.md` explains the design rationale, `docs/METRICS_GUIDE.md` covers which metric to use when, and `docs/RUNBOOK.md` covers CI gating and monitoring.

## Commands

```bash
pip install -e ".[dev]"            # pytest + ruff; other extras: llm (deepeval, ragas), dashboard (streamlit, pandas, requests)

pytest                             # offline suite, no API key needed; this is the CI merge gate
pytest tests/test_stats.py         # one file
pytest tests/test_stats.py -k name # one test
ruff check evalforge/              # lint, same scope as CI

evalforge evaluate golden_datasets/v1_basic.json [--metrics a,b] [--config-name X] [--threshold 0.7] [--db path]
evalforge history
evalforge compare <run_a> <run_b>
evalforge diagnose-run <run_id>
evalforge redteam scan --target naive [--save-regressions out.json]
evalforge dataset diff old.json new.json

uvicorn evalforge.api.server:app --reload   # API on :8000
streamlit run dashboard/app.py              # needs the API running; URL is hardcoded to localhost:8000
```

The `Makefile` wraps most of these, but `make clean` relies on Unix `rm`/`find`.

`tests/test_rag_regression.py` is the only LLM-judged test file. It skips without `OPENAI_API_KEY`. With a key set, it also needs the `llm` extra, which the CI job does not currently install.

## Architecture

Flow: `datasets.load()` → `list[EvalTestCase]` → `EvalRunner.run()` → `EvalRun` → `EvalStore.save_run()` (SQLite) → read by the CLI, `comparison/`, and the FastAPI layer. The dashboard only talks to the API, never to the DB.

**Metric interface.** Every metric, regex or LLM judge, subclasses `Metric` (`core/metric_base.py`) and implements `score(tc) -> (float, reason)`. The base `evaluate()` clamps to 0..1 and applies the threshold. The runner never branches on metric type, so keep it that way. Higher is always better: `pii_leak` = 1.0 means clean, and `refusal` = 1.0 means it did not refuse.

**Registry.** `metrics/__init__.py` maps names to instances, and the runner and CLI only pass strings:
- New heuristic: add the class to `_HEURISTIC`.
- New GEval rubric: add to `_RUBRICS` in `custom_geval.py`; it registers automatically.
- New DeepEval metric: add to `_DEEPEVAL_METRICS` in `builtin.py` and to the hardcoded list in `list_metrics()`.
- `CompositeMetric` is not in the registry, so it is usable from Python only.

**Offline-first constraint.** Core install, tests, stats, red-team, and monitor must work with no API key and no optional dependencies. Inside the `evalforge` package, import `deepeval` and similar libraries within functions, never at module top level, and call `_require_key()` first. Statistics are deliberately pure stdlib (no numpy/scipy), and the bootstrap is seeded for determinism.

**Store.** All SQL lives in `EvalStore`. `eval_results` has one row per (case, metric). The API always opens `evalforge.db` in the current directory (`get_store()`), so runs saved with a different `--db` don't appear in the API or dashboard.

**Red-team.** A target is a plain callable `(prompt, context) -> response`. Each `Attack` carries its own offline `succeeded` predicate, where `True` means the attack won. The CLI only offers the `naive` and `hardened` demo targets; to scan a real pipeline, call `evalforge.redteam.scan()` from Python.

## Gotchas

- EvalForge scores the `actual_output` already in the dataset; it does not run a pipeline. `configs/*.yaml` are documentation only and no code loads them. `--config-name` is just a label.
- `compare` pairs scores by sorting on `test_case_id` and checks only that the counts match, not that the IDs match. Give dataset cases stable explicit `id`s: missing ones get random IDs on each load, which silently mispairs cases.
- CSV datasets need a non-empty `id` column. The loader passes `id=None` otherwise, which fails Pydantic validation.
- `evalforge evaluate` exits 0 even when metrics fall below threshold, so it cannot gate CI by itself. Gates are pytest assertions.
- The CLI never sets `dataset_version`, so every stored run says `v1`. `content_hash()` covers only `input` and `expected_output`.
- Cases from `--save-regressions` have an empty `expected_output`, so `keyword_recall` passes them vacuously. They also store the bad response as `actual_output`, so they need a fresh output and a suitable metric to act as real guards.
