"""Percentile bootstrap intervals. `correct` has shape (seeds, incidents)."""
from __future__ import annotations

import numpy as np


def bootstrap(correct: np.ndarray, other: np.ndarray | None = None, n: int = 10_000,
              level: float = 0.95) -> tuple[float, float, float]:
    """Mean and interval (95% unless `level` is given); with `other`, of the paired difference correct - other.

    Test incidents and training seeds are both resampled, because both are sources of luck.
    """
    d = np.atleast_2d(correct).astype(float)
    if other is not None:
        d = d - np.atleast_2d(other)
    rng = np.random.default_rng(0)
    means = [d[rng.integers(d.shape[0], size=d.shape[0])][:, rng.integers(d.shape[1], size=d.shape[1])].mean()
             for _ in range(n)]
    return float(d.mean()), float(np.quantile(means, (1 - level) / 2)), float(np.quantile(means, (1 + level) / 2))
