"""Dataset versioning helpers.

Knowing *what changed* between two versions of a golden set matters: if your
pass rate drops, the first question is always "did the model regress or did the
dataset change underneath me?" A content hash pins a version; a diff tells you
which cases were added, removed, or edited.
"""

from __future__ import annotations

import hashlib
import json

from evalforge.core.models import EvalTestCase


def content_hash(cases: list[EvalTestCase]) -> str:
    """Stable hash of the golden part of a dataset: questions and expected answers.

    Independent of ordering. Deliberately ignores actual_output and
    retrieval_context, which the pipeline under test produces: two configs run
    over the same golden set should share a hash.
    """
    fingerprints = sorted(
        hashlib.sha256(
            json.dumps(
                {"input": c.input, "expected_output": c.expected_output},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        for c in cases
    )
    return hashlib.sha256("".join(fingerprints).encode()).hexdigest()[:12]


def diff(old: list[EvalTestCase], new: list[EvalTestCase]) -> dict:
    old_by_id = {c.id: c for c in old}
    new_by_id = {c.id: c for c in new}

    added = [cid for cid in new_by_id if cid not in old_by_id]
    removed = [cid for cid in old_by_id if cid not in new_by_id]
    changed = [
        cid for cid in new_by_id
        if cid in old_by_id and _changed(old_by_id[cid], new_by_id[cid])
    ]
    return {
        "added": added,
        "removed": removed,
        "changed": changed,
        "old_hash": content_hash(old),
        "new_hash": content_hash(new),
    }


def _changed(a: EvalTestCase, b: EvalTestCase) -> bool:
    return (a.input, a.actual_output, a.expected_output, a.retrieval_context) != (
        b.input, b.actual_output, b.expected_output, b.retrieval_context
    )
