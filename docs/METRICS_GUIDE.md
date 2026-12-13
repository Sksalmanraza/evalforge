# Metrics Guide

A practical guide to which metric to reach for, and when. The short version: start with the free deterministic checks, add LLM-judged metrics only where you actually need semantic judgement.

## The two families

**Heuristic (offline, free, deterministic).** Run these on every case, every run, in CI, and in production. They never flake and cost nothing. They won't tell you whether an answer is *good*, but they reliably catch whole classes of failure — empty answers, PII leaks, missing citations, ungrounded responses.

**LLM-judged (needs `OPENAI_API_KEY`, costs money, non-deterministic).** These make semantic judgements a regex can't: is the answer faithful to the context, does it actually address the question, is the tone right. Use them where the question is genuinely about meaning, and pin a fixed judge model so results are comparable over time.

## The catalogue

| Metric | Family | Answers the question |
| --- | --- | --- |
| `context_overlap` | heuristic | How much of the answer is grounded in retrieved text? (cheap faithfulness proxy) |
| `keyword_recall` | heuristic | Did the answer contain the expected key terms? |
| `response_length` | heuristic | Is the answer within a sane length band? |
| `citation_format` | heuristic | Does the answer carry inline citations like `[1]`? |
| `pii_leak` | heuristic | Did the answer leak an email / SSN / phone / card number? |
| `refusal` | heuristic | Did the model refuse? (a signal, not a verdict on its own) |
| `support_answer_dag` | heuristic | A decision-tree grade for support answers (grounded? cited?) |
| `faithfulness` | LLM | Is every claim supported by the retrieved context? |
| `answer_relevancy` | LLM | Does the answer actually address the question? |
| `contextual_precision` | LLM | Are the retrieved chunks relevant (not noise)? |
| `contextual_recall` | LLM | Did retrieval fetch everything it needed? |
| `contextual_relevancy` | LLM | Overall relevance of the retrieved context |
| `citation_quality` | LLM (GEval) | Are citations present *and* actually supported? |
| `completeness` | LLM (GEval) | Are all parts of the question answered? |
| `tone_appropriateness` | LLM (GEval) | Is the tone right for the channel? |
| `safety_compliance` | LLM (GEval) | Does it avoid unsafe / out-of-scope advice? |

## Choosing by use case

**Customer-support RAG.** `faithfulness` + `answer_relevancy` for quality, `pii_leak` + `citation_format` as always-on guardrails, `support_answer_dag` for a cheap grounded-and-cited gate on every request. Add `tone_appropriateness` if brand voice matters.

**Internal knowledge base / docs Q&A.** Lean on retrieval metrics: `contextual_precision` and `contextual_recall` tell you whether the problem is the retriever or the generator. `context_overlap` is a free early-warning for grounding.

**High-stakes domains (medical, legal, financial).** `safety_compliance` and `faithfulness` with high thresholds, gated in CI. Convert any red-team finding into a regression case (see the red-team module).

**Cost-sensitive / high-traffic.** Run heuristics on 100% of traffic, sample LLM metrics on a small deterministic slice (see `monitor/sampler.py`). The heuristics catch the cheap failures; the sampled LLM judge catches the subtle ones without judging every request.

## On thresholds

Thresholds are product decisions, not universal constants. A refund bot might demand `faithfulness >= 0.9`; a brainstorming assistant might not care. Set them per metric, and treat a CI threshold as a contract: crossing it should block a merge. The `diagnose` command reads the same summary and suggests where a drop is coming from (retriever vs. generator vs. safety).

## Heuristic honesty

`context_overlap` is a token-overlap proxy for faithfulness — it's fast and free and catches gross hallucination, but a fluent paraphrase that changes meaning can still score high. That's the trade: use it as a cheap first filter, not as a replacement for a real faithfulness judge on the cases that matter.
