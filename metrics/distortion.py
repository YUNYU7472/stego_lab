from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def modification_count(mask: np.ndarray) -> int:
    """Number of modified pixels R."""
    if not isinstance(mask, np.ndarray) or mask.dtype != bool:
        raise TypeError("mask must be a boolean numpy.ndarray")
    return int(mask.sum())


def modification_rate(mask: np.ndarray) -> float:
    """Modification rate d = R / n."""
    r = modification_count(mask)
    n = int(mask.size)
    return float(r) / float(n)


def mean_abs_delta(delta: np.ndarray) -> float:
    """Mean absolute modification magnitude E[|e|]."""
    if not isinstance(delta, np.ndarray):
        raise TypeError("delta must be a numpy.ndarray")
    if delta.dtype.kind not in ("i", "u"):
        raise TypeError("delta must be an integer array (e.g., int16)")
    return float(np.mean(np.abs(delta.astype(np.int32, copy=False))))


def embedding_efficiency(payload_bits: int, mask: np.ndarray) -> float:
    """Embedding efficiency η = k / R (bits per modified pixel).

    If R == 0, returns +inf when k>0, else 0.
    """
    if payload_bits < 0:
        raise ValueError("payload_bits must be non-negative")
    r = modification_count(mask)
    if r == 0:
        return float("inf") if payload_bits > 0 else 0.0
    return float(payload_bits) / float(r)


def delta_histogram(delta: np.ndarray) -> Dict[int, int]:
    """Histogram of delta values (e.g., counts of -1,0,+1)."""
    if not isinstance(delta, np.ndarray):
        raise TypeError("delta must be a numpy.ndarray")
    vals, counts = np.unique(delta.astype(np.int16, copy=False), return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, counts)}
