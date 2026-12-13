.PHONY: install install-dev test lint eval api dashboard clean

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check evalforge/

eval:
	evalforge evaluate golden_datasets/v1_basic.json --fail-under 0.5

api:
	uvicorn evalforge.api.server:app --reload

dashboard:
	streamlit run dashboard/app.py

clean:
	rm -f *.db
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
