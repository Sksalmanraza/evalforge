"""Load golden datasets from disk into EvalTestCase objects.

JSON is the native format (it round-trips the model cleanly). CSV is supported
for the common case where someone hands you a spreadsheet of questions and
answers -- retrieval_context can be a `|`-separated column.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from evalforge.core.models import EvalTestCase


def load(path: str | Path) -> list[EvalTestCase]:
    path = Path(path)
    if path.suffix == ".json":
        return _load_json(path)
    if path.suffix == ".csv":
        return _load_csv(path)
    raise ValueError(f"unsupported dataset format: {path.suffix} (use .json or .csv)")


def _load_json(path: Path) -> list[EvalTestCase]:
    raw = json.loads(path.read_text())
    if not isinstance(raw, list):
        raise ValueError("JSON dataset must be a list of test cases")
    return [EvalTestCase(**tc) for tc in raw]


def _load_csv(path: Path) -> list[EvalTestCase]:
    cases = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            context = row.get("retrieval_context", "")
            cases.append(EvalTestCase(
                id=row.get("id") or None,
                input=row["input"],
                actual_output=row["actual_output"],
                retrieval_context=[c for c in context.split("|") if c.strip()],
                expected_output=row.get("expected_output") or None,
            ))
    return cases


def save(cases: list[EvalTestCase], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [c.model_dump() for c in cases]
    path.write_text(json.dumps(payload, indent=2))
