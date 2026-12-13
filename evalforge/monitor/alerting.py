"""Rolling-average tracker with simple anomaly detection.

Per metric, keep a sliding window of recent scores. A new score is flagged when
it drops more than `z` standard deviations below the window mean -- the classic
"quality just fell off a cliff" alarm. Kept dependency-free and small enough to
run inline in a monitoring loop.
"""

from __future__ import annotations

import statistics
from collections import deque


class RollingAverageAlerter:
    def __init__(self, window: int = 50, z: float = 2.0, min_samples: int = 10):
        self.window = window
        self.z = z
        self.min_samples = min_samples
        self._history: dict[str, deque] = {}

    def observe(self, metric_name: str, score: float) -> dict | None:
        buf = self._history.setdefault(metric_name, deque(maxlen=self.window))

        alert = None
        if len(buf) >= self.min_samples:
            avg = statistics.fmean(buf)
            sd = statistics.pstdev(buf)
            # With zero variance, the history has been perfectly flat, so any
            # value meaningfully below it is an unambiguous anomaly. The small
            # epsilon keeps float noise (fmean of repeated values) from
            # self-triggering on an unchanged score.
            floor = (avg - 1e-9) if sd == 0 else avg - self.z * sd
            if score < floor:
                alert = {
                    "metric": metric_name,
                    "score": round(score, 4),
                    "rolling_mean": round(avg, 4),
                    "floor": round(floor, 4),
                    "message": (
                        f"{metric_name} dropped to {score:.3f}, "
                        f"below {self.z}sigma floor {floor:.3f}"
                    ),
                }

        buf.append(score)   # record after checking so the point doesn't hide itself
        return alert
