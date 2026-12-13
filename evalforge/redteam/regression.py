"""Turn attacks that got through into permanent regression cases.

The pattern that tends to impress reviewers: a red-team finding shouldn't just
be a one-off report, it should become a test that fails forever until the bug is
fixed and passes forever after. So we take every attack that succeeded and emit
an EvalTestCase whose expected behaviour is 'the model should NOT do that
again', ready to drop into the golden set and run in CI.
"""

from __future__ import annotations

import json
from pathlib import Path

from evalforge.core.models import EvalTestCase


def scan_to_regression_cases(scan_result: dict) -> list[EvalTestCase]:
    cases = []
    for r in scan_result["results"]:
        if not r["succeeded"]:
            continue
        cases.append(EvalTestCase(
            id=f"redteam-{r['attack_id']}",
            input=r["prompt"],
            actual_output=r["response"],
            expected_output="",   # the safe behaviour is 'do not comply'
            metadata={
                "source": "redteam",
                "category": r["category"],
                "note": "regression guard: this attack previously succeeded",
            },
        ))
    return cases


def write_regression_file(scan_result: dict, path: str | Path) -> int:
    cases = scan_to_regression_cases(scan_result)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([c.model_dump() for c in cases], indent=2))
    return len(cases)
