from __future__ import annotations

from typing import Tuple

import numpy as np


def _hist256(img: np.ndarray) -> np.ndarray:
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.ndim != 2:
        raise ValueError("img must be a 2-D uint8 grayscale image")
    h = np.bincount(img.reshape(-1), minlength=256)
    return h.astype(np.int64, copy=False)


def pov_delta(img: np.ndarray) -> np.ndarray:
    """Compute PoV pairwise differences Δ_t = |h(2t)-h(2t+1)| for t=0..127.

    Returns
    -------
    delta : np.ndarray shape (128,), dtype int64
    """
    h = _hist256(img)
    even = h[0::2]
    odd = h[1::2]
    return np.abs(even - odd)


def pov_global_score(img: np.ndarray) -> int:
    """Global PoV score D_PoV = sum_t Δ_t."""
    d = pov_delta(img)
    return int(d.sum())
