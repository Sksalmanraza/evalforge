"""Load golden datasets from disk into EvalTestCase objects.

JSON is the native format (it round-trips the model cleanly). CSV is supported
for the common case where someone hands you a spreadsheet of questions and
answers -- retrieval_context can be a `|`-separated column.

Cases without an id get a stable one derived from their input (see EvalTestCase).
IDs must be unique within a dataset, because comparing two runs joins on them.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from evalforge.core.models import EvalTestCase


def load(path: str | Path) -> list[EvalTestCase]:
    path = Path(path)
    if path.suffix == ".json":
        cases = _load_json(path)
    elif path.suffix == ".csv":
        cases = _load_csv(path)
    else:
        raise ValueError(f"unsupported dataset format: {path.suffix} (use .json or .csv)")
    _check_unique_ids(cases)
    return cases


def _check_unique_ids(cases: list[EvalTestCase]) -> None:
    duplicates = sorted(cid for cid, n in Counter(c.id for c in cases).items() if n > 1)
    if duplicates:
        raise ValueError(
            f"duplicate case id(s): {', '.join(duplicates)}. Cases without an id get one "
            "from their input text, so give cases that share an input explicit, unique ids."
        )


def _load_json(path: Path) -> list[EvalTestCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("JSON dataset must be a list of test cases")
    return [EvalTestCase(**tc) for tc in raw]


def _load_csv(path: Path) -> list[EvalTestCase]:
    cases = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            context = row.get("retrieval_context") or ""
            cases.append(EvalTestCase(
                id=row.get("id") or "",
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
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
