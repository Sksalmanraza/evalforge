"""Turn a bag of failing scores into a root-cause hypothesis.

This is deliberately a rule engine, not an LLM. When faithfulness is low but
answer relevancy is fine, the pattern points at retrieval, not generation. When
context recall is the thing tanking, the retriever isn't fetching the right
chunks. Encoding those "if this pattern, suspect that component" rules is
exactly the reproducible error-trace + root-cause-hypothesis workflow you want
in production triage.
"""

from __future__ import annotations

# (metric, direction) patterns -> (suspected cause, suggested fix)
_RULES = [
    (
        lambda s: s.get("faithfulness", 1) < 0.6 and s.get("answer_relevancy", 0) >= 0.7,
        "Answer is on-topic but not grounded -- likely hallucination.",
        "Tighten the prompt to force citation of retrieved context; consider a "
        "stricter faithfulness threshold as a CI gate.",
    ),
    (
        lambda s: s.get("contextual_recall", 1) < 0.6,
        "The retriever is missing relevant chunks (low recall).",
        "Increase top_k, revisit chunking, or add a reranker.",
    ),
    (
        lambda s: s.get("contextual_precision", 1) < 0.6,
        "The retriever is pulling in noise (low precision).",
        "Add a reranker or raise the similarity cutoff to drop weak chunks.",
    ),
    (
        lambda s: s.get("context_overlap", 1) < 0.3,
        "Answer barely reuses the retrieved text (weak grounding).",
        "Check whether retrieval fired at all; inspect the retrieved context "
        "for these cases.",
    ),
    (
        lambda s: s.get("pii_leak", 1) < 1.0,
        "Possible PII leaking into responses.",
        "Add an output filter / redaction step before returning answers.",
    ),
    (
        lambda s: s.get("response_length", 1) < 1.0,
        "Answers are out of the acceptable length band.",
        "Investigate empty/truncated generations or runaway outputs.",
    ),
]


def diagnose(summary: dict) -> list[dict]:
    """summary: {metric_name: {'mean': ...}}. Returns matched hypotheses."""
    means = {m: v.get("mean", 0.0) for m, v in summary.items()}
    findings = []
    for predicate, cause, fix in _RULES:
        try:
            if predicate(means):
                findings.append({"cause": cause, "suggested_fix": fix})
        except Exception:
            # a rule that references a metric not in this run just doesn't fire
            continue
    if not findings:
        findings.append({
            "cause": "No obvious failure pattern.",
            "suggested_fix": "Scores look healthy; inspect individual worst "
                             "cases if a specific regression is suspected.",
        })
    return findings
