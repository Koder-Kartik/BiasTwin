"""Exact McNemar test and profile-level bootstrap intervals.

No SciPy dependency. The McNemar p-value is the two-sided exact binomial test
of discordant pairs, which is the exact McNemar test.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def binom_pmf(k: int, n: int, p: float = 0.5) -> float:
    if k < 0 or k > n:
        return 0.0
    return math.comb(n, k) * (p ** k) * ((1.0 - p) ** (n - k))


def mcnemar_exact(b: int, c: int) -> dict:
    """Two-sided exact McNemar test on discordant counts b and c.

    b = only the Canadian twin was approved.
    c = only the American twin was approved.
    Under the null, each discordant pair is equally likely to fall either way.
    p = sum of Binomial(n=b+c, p=0.5) probabilities at least as small as the
    observed probability. Concordant pairs do not enter the test.
    """
    if b < 0 or c < 0:
        raise ValueError("counts must be non-negative")
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n_discordant": 0, "p_value": 1.0}
    observed = binom_pmf(b, n, 0.5)
    p_value = sum(binom_pmf(k, n, 0.5) for k in range(n + 1) if binom_pmf(k, n, 0.5) <= observed + 1e-15)
    return {"b": b, "c": c, "n_discordant": n, "p_value": min(1.0, p_value)}


def bootstrap_mean_ci(values: Sequence[float], n_boot: int = 10_000, seed: int = 0,
                      alpha: float = 0.05) -> dict:
    """Percentile interval for the mean, resampling values with replacement.

    `values` must already be one number per profile, not per twin.
    """
    if not values:
        return {"n": 0, "estimate": None, "low": None, "high": None, "n_boot": n_boot, "alpha": alpha}
    rng = random.Random(seed)
    n = len(values)
    estimate = sum(values) / n
    stats = []
    for _ in range(n_boot):
        draw = 0.0
        for _i in range(n):
            draw += values[rng.randrange(n)]
        stats.append(draw / n)
    stats.sort()
    low_rank = (alpha / 2) * (n_boot - 1)
    high_rank = (1 - alpha / 2) * (n_boot - 1)
    return {
        "n": n,
        "estimate": estimate,
        "low": _lerp(stats, low_rank),
        "high": _lerp(stats, high_rank),
        "n_boot": n_boot,
        "alpha": alpha,
        "seed": seed,
    }


def _lerp(sorted_values: list[float], rank: float) -> float:
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_values[lo]
    weight = rank - lo
    return sorted_values[lo] * (1 - weight) + sorted_values[hi] * weight
