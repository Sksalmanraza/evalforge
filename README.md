# EvalForge

[![EvalForge CI](https://github.com/Sksalmanraza/evalforge/actions/workflows/eval-ci.yml/badge.svg?branch=main)](https://github.com/Sksalmanraza/evalforge/actions/workflows/eval-ci.yml)

**A RAG evaluation toolkit: score a golden dataset, compare two configs with a paired bootstrap, get a root-cause hypothesis, and gate CI on the result.**

EvalForge scores answers your RAG pipeline has **already produced**. You give it a dataset of questions, answers and retrieved context; it does not run the pipeline for you.

It works **without an API key**. The 7 heuristic metrics, the comparison, the diagnosis and the monitoring helpers are offline and deterministic. The 9 LLM-judged metrics (faithfulness, answer relevancy, GEval rubrics and so on) run through [DeepEval](https://github.com/confident-ai/deepeval) and need `OPENAI_API_KEY`.

---

## Quick start

Needs Python 3.11 or newer. Run this from a clone of the repo:

```bash
pip install -e .
evalforge evaluate golden_datasets/v1_basic.json
```

Actual output (your run ID will differ):

```
==============================================================
EvalForge run run-b36594f2  |  config=default  |  5 cases
==============================================================
  context_overlap          mean=0.532  pass_rate=20%  (n=5)
  keyword_recall           mean=0.715  pass_rate=80%  (n=5)
  response_length          mean=1.000  pass_rate=100%  (n=5)
  pii_leak                 mean=1.000  pass_rate=100%  (n=5)
==============================================================
FAILED: mean below 0.7 for context_overlap (0.532)
```

**That failure is expected.** One of the five answers contradicts its context on purpose, and `context_overlap` is a strict word-matching check that also marks down good paraphrases. Thresholds are meant to be tuned for your data.

### Gating CI

`evaluate` sets its exit code, so it can block a merge:

| Exit code | Meaning |
| --- | --- |
| 0 | Every metric's mean met the gate |
| 1 | At least one metric's mean was below it (the run is still saved) |
| 2 | The evaluation could not run: bad file, unknown metric, missing key, judge error |

```bash
evalforge evaluate golden_datasets/v1_basic.json --fail-under 0.5   # passes
```

`--threshold` (default 0.7) decides whether each *case* passes. The gate uses the same value unless you set `--fail-under`.

### Comparing two configs

Run both configs on the same questions, save each config's answers as a dataset with the **same case IDs**, then:

```bash
evalforge evaluate baseline.json --config-name baseline
evalforge evaluate reranker.json --config-name reranker
evalforge history                    # shows the run IDs
evalforge compare <run_a> <run_b>
```

For each metric you get both means, the delta, a 95% confidence interval and a p-value, from 10,000 seeded paired-bootstrap resamples. Scores are matched by case ID, and runs that cover different cases are rejected. With only a handful of cases, treat the p-value as a rough guide.

### LLM-judged metrics

```bash
pip install -e ".[llm]"
export OPENAI_API_KEY=sk-...         # PowerShell: $env:OPENAI_API_KEY = "sk-..."
evalforge evaluate golden_datasets/v1_basic.json --metrics faithfulness,answer_relevancy
```

These call a paid API and their scores vary between runs.

### Dataset format

A JSON list, or a CSV with the same columns (separate `retrieval_context` chunks with `|`):

```json
[
  {
    "id": "tc-001",
    "input": "What is the refund window?",
    "actual_output": "30 days [1].",
    "retrieval_context": ["Refunds are available within 30 days."],
    "expected_output": "30 days."
  }
]
```

`id` is optional. Without one, a case gets a stable ID hashed from its `input`. IDs must be unique within a dataset.

---

## Architecture at a glance

```
            dataset (json/csv)
                  │
                  ▼
        ┌───────────────────┐     metrics registry
        │    EvalRunner     │◀──── heuristic (offline)  ─ context_overlap, pii_leak, DAG...
        │                   │◀──── LLM-judged (key)     ─ faithfulness, GEval rubrics...
        └─────────┬─────────┘
                  │  EvalRun (per-case scores + summary)
                  ▼
        ┌───────────────────┐
        │  EvalStore (SQLite)│──▶ FastAPI ──▶ Streamlit dashboard
        └─────────┬─────────┘
                  │
     ┌────────────┴────────────┐
     ▼                         ▼
 comparison                diagnosis
 (paired bootstrap)        (rule-based root cause)
```

Every metric — whether it's a regex or a GPT-4o judge — implements the same tiny `Metric` interface (`score(test_case) -> (float, reason)`), so the runner never has to care which is which. That single abstraction is what makes the offline/LLM split clean. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## What's in the box

| Module | What it does |
| --- | --- |
| `core/` | Data models, the unified runner, and the SQLite store |
| `metrics/` | Heuristic metrics (offline), DeepEval wrappers, GEval rubrics, a DAG metric, composites |
| `datasets/` | Load JSON/CSV, hash and diff dataset versions |
| `comparison/` | Paired-bootstrap A/B testing and rule-based failure diagnosis |
| `monitor/` | In-process building blocks: hash-based sampling, a background eval worker, rolling-average alerts |
| `api/` | FastAPI read layer over the store |
| `dashboard/` | Streamlit UI (overview and diagnosis, trends, comparison, failures) |

**16 built-in metrics.** Run `evalforge metrics` to list them; [`docs/METRICS_GUIDE.md`](docs/METRICS_GUIDE.md) says when to use each.

- Offline (7): `context_overlap`, `keyword_recall`, `response_length`, `citation_format`, `pii_leak`, `refusal`, `support_answer_dag`
- LLM-judged via DeepEval (5): `faithfulness`, `answer_relevancy`, `contextual_precision`, `contextual_recall`, `contextual_relevancy`
- LLM-judged GEval rubrics (4): `citation_quality`, `completeness`, `tone_appropriateness`, `safety_compliance`

---

## Running the pieces

```bash
# Tests: offline, no key needed
pip install -e ".[dev]"
pytest

# Root-cause hypothesis for a run
evalforge diagnose-run <run_id>

# API, reads evalforge.db from the current directory
uvicorn evalforge.api.server:app --reload      # http://localhost:8000/docs

# Dashboard, in a second terminal with the API running
pip install -e ".[dashboard]"
streamlit run dashboard/app.py
```

Runnable scripts are in [`examples/`](examples/). Run them from the repo root.

### What the tests do and don't prove

The default suite runs offline. It checks the LLM adapters against a stand-in for DeepEval, and CI repeats that against the real library with only the judge call replaced. Whether a live judge scores sensibly is covered only by `tests/test_rag_regression.py`, which is skipped unless `OPENAI_API_KEY` is set.

---

## Roadmap

Not in the repo today:

- **Red-team scanner.** An early version was removed: it could only attack built-in demo targets from the CLI, and the regression cases it generated had no expected answer, so `keyword_recall` passed them automatically. It should come back with support for real pipelines and regression cases that can fail.
- **Synthetic golden data.** Generate draft cases from source documents for human review.
- **RAGAS backend.** A second adapter behind the same `Metric` interface.
- **Production monitoring service.** Put a real queue and persistent alert state behind the current in-process `monitor/` pieces.

---

## Why this exists / about me

I come from a QA and test-automation background, and moving into LLM evaluation, the thing that struck me is how much of the discipline is *the same* — golden datasets are just fixtures, and CI gates are still CI gates. What's new is the non-determinism and the cost of an LLM judge, which is exactly why EvalForge treats free, deterministic checks as first-class rather than an afterthought.

I built this to have one artifact that covers the evaluation workflow end to end — dataset design, metric implementation, paired statistics, diagnosis and CI gating — instead of a pile of disconnected notebooks.

## License

MIT — see [`LICENSE`](LICENSE).
