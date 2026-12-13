"""Generate synthetic golden data from source documents using DeepEval's
Synthesizer.

This is the one dataset feature that needs an LLM (and therefore a key). It's
lazily imported so the rest of the datasets module works without deepeval
installed. Anything it produces is flagged needs_review=True on purpose --
synthetic goldens are a starting point for a human, not a finished dataset.
"""

from __future__ import annotations

from evalforge.metrics.builtin import _require_key


class DatasetGenerator:
    def __init__(self, model: str = "gpt-4o"):
        self.model = model

    def from_documents(self, doc_paths: list[str], max_per_doc: int = 10) -> list[dict]:
        _require_key()
        try:
            from deepeval.synthesizer import Synthesizer
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "deepeval isn't installed. Install with: pip install 'evalforge[llm]'"
            ) from e

        synth = Synthesizer(model=self.model)
        synth.generate_goldens_from_docs(
            document_paths=doc_paths,
            max_goldens_per_document=max_per_doc,
        )
        return [
            {
                "input": g.input,
                "expected_output": g.expected_output,
                "retrieval_context": list(g.context or []),
                "metadata": {"source": "synthetic", "needs_review": True},
            }
            for g in synth.goldens
        ]
