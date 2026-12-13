"""Small stats toolkit for comparing two runs.

Written in plain stdlib (random + statistics) on purpose -- no numpy/scipy
dependency, and it keeps the method visible rather than hidden behind a library
call. The paired bootstrap is the right tool here because the two configs are
evaluated on the *same* test cases, so the scores are paired, and because eval
score distributions are rarely normal enough to trust a t-test blindly.
"""

from __future__ import annotations

import random
import statistics


def mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else 0.0


def paired_bootstrap(
    a: list[float],
    b: list[float],
    n_resamples: int = 10_000,
    seed: int = 12345,
) -> dict:
    """Bootstrap the mean difference (b - a) over paired samples.

    Returns the observed delta, a 95% confidence interval, and a two-sided
    p-value for H0: delta == 0.
    """
    if len(a) != len(b):
        raise ValueError("paired bootstrap needs equal-length samples")
    if not a:
        raise ValueError("no samples to compare")

    rng = random.Random(seed)
    n = len(a)
    diffs = [b[i] - a[i] for i in range(n)]
    observed = mean(diffs)

    resampled = []
    for _ in range(n_resamples):
        picks = [diffs[rng.randrange(n)] for _ in range(n)]
        resampled.append(mean(picks))
    resampled.sort()

    lo = resampled[int(0.025 * n_resamples)]
    hi = resampled[int(0.975 * n_resamples)]

    # p-value: fraction of resamples on the other side of zero from the observed
    # effect, doubled for a two-sided test. The +1s stop it ever reaching exactly
    # zero, a claim a finite number of resamples can't support.
    if observed >= 0:
        crossed = sum(1 for d in resampled if d <= 0)
    else:
        crossed = sum(1 for d in resampled if d >= 0)
    p_value = min(1.0, 2 * (crossed + 1) / (n_resamples + 1))

    return {
        "mean_a": round(mean(a), 4),
        "mean_b": round(mean(b), 4),
        "delta": round(observed, 4),
        "ci_95": [round(lo, 4), round(hi, 4)],
        "p_value": round(p_value, 4),
        "significant": p_value < 0.05,
        "n": n,
    }
