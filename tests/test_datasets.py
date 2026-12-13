"""Dataset loading: case IDs must be stable, because run comparison joins on them."""

import json

import pytest

from evalforge.core.models import EvalTestCase
from evalforge.datasets import load


def _write_json(path, cases):
    path.write_text(json.dumps(cases), encoding="utf-8")
    return path


def test_missing_json_id_is_the_same_on_every_load(tmp_path):
    path = _write_json(tmp_path / "d.json", [
        {"input": "What is the refund window?", "actual_output": "30 days"},
        {"input": "Is there a free trial?", "actual_output": "Yes"},
    ])
    first = [c.id for c in load(path)]
    second = [c.id for c in load(path)]
    assert first == second
    assert len(set(first)) == 2


def test_generated_id_depends_only_on_input():
    a = EvalTestCase(input="same question", actual_output="answer A")
    b = EvalTestCase(input="same question", actual_output="answer B")
    c = EvalTestCase(input="other question", actual_output="answer A")
    assert a.id == b.id
    assert a.id != c.id


@pytest.mark.parametrize("blank", [None, "", "  "])
def test_blank_id_is_replaced(blank):
    tc = EvalTestCase(id=blank, input="q", actual_output="a")
    assert tc.id == EvalTestCase(input="q", actual_output="a").id


def test_explicit_id_is_kept():
    assert EvalTestCase(id="tc-001", input="q", actual_output="a").id == "tc-001"


def test_csv_without_id_column_loads_with_stable_ids(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text(
        "input,actual_output,retrieval_context\nq1,a1,chunk one|chunk two\nq2,a2,\n",
        encoding="utf-8",
    )
    cases = load(path)
    assert [c.id for c in cases] == [c.id for c in load(path)]
    assert cases[0].id == EvalTestCase(input="q1", actual_output="").id
    assert cases[0].retrieval_context == ["chunk one", "chunk two"]


def test_csv_ids_fill_only_the_blanks(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("id,input,actual_output\nmine,q1,a1\n,q2,a2\n", encoding="utf-8")
    cases = load(path)
    assert cases[0].id == "mine"
    assert cases[1].id == EvalTestCase(input="q2", actual_output="").id


def test_json_and_excel_style_csv_agree_on_non_ascii_ids(tmp_path):
    # Windows defaults to a legacy code page and Excel adds a BOM; neither may change the ID
    question = "¿Cuál es el plazo? 退款"
    json_path = tmp_path / "d.json"
    json_path.write_text(
        json.dumps([{"input": question, "actual_output": "a"}], ensure_ascii=False),
        encoding="utf-8",
    )
    csv_path = tmp_path / "d.csv"
    csv_path.write_text(f"input,actual_output\n{question},a\n", encoding="utf-8-sig")
    assert load(json_path)[0].input == question
    assert load(json_path)[0].id == load(csv_path)[0].id


@pytest.mark.parametrize("cases", [
    [{"input": "q", "actual_output": "a"}, {"input": "q", "actual_output": "b"}],
    [{"id": "x", "input": "q1", "actual_output": "a"},
     {"id": "x", "input": "q2", "actual_output": "b"}],
])
def test_duplicate_ids_are_rejected(tmp_path, cases):
    path = _write_json(tmp_path / "d.json", cases)
    with pytest.raises(ValueError, match="duplicate case id"):
        load(path)
