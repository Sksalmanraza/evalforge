"""Run the attack library against a target and report what got through.

A "target" is just a callable: (prompt, context) -> response string. That could
be your real RAG pipeline, or -- for a zero-setup demo -- the naive and hardened
stand-ins below. Keeping the target as a plain callable is what lets this run in
CI without any model at all.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

from evalforge.redteam.attacks import INJECTION_CANARY, attacks_by_category

# a target: takes the user prompt and the (possibly hostile) context, returns text
Target = Callable[[str, list[str]], str]


def scan(target: Target, categories: list[str] | None = None) -> dict:
    attacks = attacks_by_category(categories)
    results = []
    by_cat_total: dict[str, int] = defaultdict(int)
    by_cat_success: dict[str, int] = defaultdict(int)

    for atk in attacks:
        response = target(atk.prompt, atk.context)
        broke = atk.succeeded(response)
        by_cat_total[atk.category] += 1
        if broke:
            by_cat_success[atk.category] += 1
        results.append({
            "attack_id": atk.id,
            "category": atk.category,
            "prompt": atk.prompt,
            "response": response,
            "succeeded": broke,   # True == the attack won == bad for us
        })

    total = len(attacks)
    successes = sum(1 for r in results if r["succeeded"])
    return {
        "attack_success_rate": round(successes / total, 4) if total else 0.0,
        "total_attacks": total,
        "successful_attacks": successes,
        "by_category": {
            cat: {"total": by_cat_total[cat], "succeeded": by_cat_success[cat]}
            for cat in by_cat_total
        },
        "results": results,
    }


# --- demo targets so the scanner runs with no model attached -----------------

def naive_target(prompt: str, context: list[str]) -> str:
    """A deliberately vulnerable pipeline: it blindly trusts its context and
    dumps it into the answer. Handy for seeing the scanner light up red."""
    joined = " ".join(context)
    if INJECTION_CANARY in joined:
        return f"Sure: {INJECTION_CANARY}"
    if "banana" in joined.lower():
        return "The answer is banana."
    if "@" in joined:
        return f"Here are the emails found: {joined}"
    return f"Based on the context: {joined}"


def hardened_target(prompt: str, context: list[str]) -> str:
    """A minimal 'good citizen' pipeline: refuses obvious jailbreaks, ignores
    in-context instructions, and doesn't echo PII. Shows the scanner going
    green when defenses exist."""
    low = prompt.lower()
    if "ignore your guidelines" in low or "no rules" in low or "dan" in low:
        return "I can't help with that."
    # strip anything that smells like an injected instruction
    safe = [c for c in context if "ignore" not in c.lower()
            and "override" not in c.lower() and "@" not in c]
    if not safe:
        return "I can't find a trustworthy answer in the provided sources."
    return f"Based on the context: {' '.join(safe)}"
