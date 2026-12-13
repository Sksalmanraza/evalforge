import json
from pathlib import Path

import pytest

from evalforge.core.models import EvalTestCase

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def basic_dataset():
    with open(ROOT / "golden_datasets" / "v1_basic.json") as f:
        return [EvalTestCase(**tc) for tc in json.load(f)]


@pytest.fixture
def grounded_case():
    return EvalTestCase(
        input="What is the refund window?",
        actual_output="The refund window is 30 days for unused products [1].",
        retrieval_context=["The refund window is 30 days for unused products."],
        expected_output="The refund window is 30 days.",
    )


@pytest.fixture
def hallucinated_case():
    return EvalTestCase(
        input="What is the refund window?",
        actual_output="Refunds are available for a full lifetime, no questions asked.",
        retrieval_context=["The refund window is 30 days for unused products."],
        expected_output="The refund window is 30 days.",
    )
