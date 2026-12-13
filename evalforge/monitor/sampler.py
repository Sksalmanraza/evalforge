"""Deterministic traffic sampling for online eval.

You can't afford to evaluate every production request (LLM judges cost money and
add latency), so you sample. The trick that matters: sample by *hashing a stable
key* rather than rolling a die. Hashing means the same request id is always
either in or out of the sample, which makes online eval reproducible and lets
you reason about coverage. random.random() can't give you that.
"""

from __future__ import annotations

import hashlib


class HashSampler:
    def __init__(self, sample_rate: float = 0.05):
        if not 0.0 <= sample_rate <= 1.0:
            raise ValueError("sample_rate must be between 0 and 1")
        self.sample_rate = sample_rate
        self._threshold = int(sample_rate * 2**32)

    def should_sample(self, key: str) -> bool:
        digest = hashlib.sha256(key.encode()).digest()
        bucket = int.from_bytes(digest[:4], "big")   # 0 .. 2^32-1
        return bucket < self._threshold
