"""EvalForge -- a unified RAG evaluation toolkit."""

__version__ = "0.1.0"

from evalforge.core import (
    EvalResult,
    EvalRun,
    EvalRunner,
    EvalStore,
    EvalTestCase,
    MetricResult,
)

__all__ = [
    "EvalTestCase",
    "MetricResult",
    "EvalResult",
    "EvalRun",
    "EvalRunner",
    "EvalStore",
    "__version__",
]
