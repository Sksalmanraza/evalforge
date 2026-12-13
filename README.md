# EvalForge

**A unified RAG evaluation toolkit — metrics, statistical comparison, red-teaming, CI gating, and production monitoring, all behind one CLI.**

Most teams evaluating a RAG system end up gluing together RAGAS for some metrics, DeepEval for others, a notebook for comparisons, and nothing at all for red-teaming or production drift. EvalForge is the tool I wanted: one place to define a golden dataset, score it, compare two configs with real statistics, attack it, wire it into CI, and watch it in production.

It also runs **without an API key**. The heuristic metrics, the bootstrap comparison, the red-team scanner, the sampler, and the alerter are all offline and deterministic — so you can `clone → install → run` in under a minute. The LLM-judged metrics (faithfulness, answer relevancy, GEval rubrics) light up the moment you set `OPENAI_API_KEY`.

---

## Quick start

```bash
pip install -e .

# 1. Score a dataset (offline, no key needed)
evalforge evaluate golden_datasets/v1_basic.json

# 2. See what you just ran
evalforge history

# 3. Red-team a pipeline
evalforge redteam scan --target naive

# 4. List every metric (offline ones vs. the ones needing a key)
evalforge metrics
```

Example output from step 1:

```
==============================================================
EvalForge run run-1a2b3c4d  |  config=default  |  5 cases
==============================================================
  context_overlap          mean=0.742  pass_rate=80%  (n=5)
  keyword_recall           mean=0.688  pass_rate=60%  (n=5)
  response_length          mean=1.000  pass_rate=100% (n=5)
  pii_leak                 mean=1.000  pass_rate=100% (n=5)
==============================================================
```

To use the LLM-judged metrics:

```bash
pip install -e ".[llm]"
export OPENAI_API_KEY=sk-...
evalforge evaluate golden_datasets/v1_basic.json --metrics faithfulness,answer_relevancy
```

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
      ┌───────────┼───────────────┬──────────────────┐
      ▼           ▼               ▼                  ▼
  comparison   diagnosis      red-team           monitor
 (bootstrap)  (root cause)  (attack→regression)  (sample+alert)
```

Every metric — whether it's a regex or a GPT-4o judge — implements the same tiny `Metric` interface (`score(test_case) -> (float, reason)`), so the runner never has to care which is which. That single abstraction is what makes the offline/LLM split clean. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## What's in the box

| Module | What it does |
| --- | --- |
| `core/` | Data models, the unified runner, and the SQLite store |
| `metrics/` | Heuristic metrics (offline), DeepEval wrappers, GEval rubrics, a DAG metric, composites |
| `datasets/` | Load JSON/CSV, version + diff datasets, generate synthetic goldens |
| `comparison/` | Paired-bootstrap A/B testing and rule-based failure diagnosis |
| `redteam/` | Attack library, offline scanner, and attack→regression conversion |
| `monitor/` | Hash-based sampling, async eval worker, rolling-average anomaly alerts |
| `api/` | FastAPI read layer over the store |
| `dashboard/` | Streamlit UI (runs, trends, comparison, failures, red-team) |

---

## Running the pieces

```bash
# API
uvicorn evalforge.api.server:app --reload      # http://localhost:8000/docs

# Dashboard (needs the dashboard extra + the API running)
pip install -e ".[dashboard]"
streamlit run dashboard/app.py

# Tests (offline suite — the CI gate)
pip install -e ".[dev]"
pytest

# Compare two runs statistically
evalforge compare run-aaaaaaa run-bbbbbbb
```

There are runnable scripts in [`examples/`](examples/) that walk through the common flows end to end.

---

## Why this exists / about me

I come from a QA and test-automation background, and moving into LLM evaluation, the thing that struck me is how much of the discipline is *the same* — golden datasets are just fixtures, CI gates are still CI gates, red-team findings are just bugs you convert into regression tests. What's new is the non-determinism and the cost of an LLM judge, which is exactly why EvalForge treats free, deterministic checks as first-class rather than an afterthought.

I built this to have one artifact that demonstrates the full evaluation lifecycle — dataset design, metric implementation, statistical rigor, adversarial testing, CI, and production monitoring — instead of a pile of disconnected notebooks.

## License

MIT — see [`LICENSE`](LICENSE).
