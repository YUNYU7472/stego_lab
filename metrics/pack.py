from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .distortion import (
    embedding_efficiency,
    mean_abs_delta,
    modification_count,
    modification_rate,
    delta_histogram,
)
from .pov import pov_global_score


def pack_metrics(
    cover: np.ndarray,
    stego: np.ndarray,
    mask: np.ndarray,
    delta: np.ndarray,
    *,
    payload_bits: int,
    alpha: Optional[float] = None,
    method: Optional[str] = None,
    image_id: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Pack core metrics into a flat dict suitable for CSV rows.

    This function defines the *stable schema* we will use in output/results_long.csv.

    Parameters
    ----------
    cover, stego : uint8 (H,W)
    mask : bool (H,W)
    delta : int array (H,W)
    payload_bits : int
    alpha : optional embedding rate used (k/n); will be recorded if provided.
    method : optional method name
    image_id : optional identifier (e.g., filename)
    extra : optional extra columns (will be merged)

    Returns
    -------
    row : dict with scalar values
    """
    if not (isinstance(cover, np.ndarray) and isinstance(stego, np.ndarray)):
        raise TypeError("cover and stego must be numpy arrays")
    if cover.shape != stego.shape:
        raise ValueError("cover and stego must have same shape")

    r = modification_count(mask)
    n = int(mask.size)

    row: Dict[str, Any] = {
        "image_id": image_id or "",
        "method": method or "",
        "alpha": float(alpha) if alpha is not None else np.nan,
        "n_pixels": n,
        "payload_bits": int(payload_bits),
        "R_modifications": r,
        "d_modification_rate": float(r) / float(n),
        "eta_efficiency": embedding_efficiency(payload_bits, mask),
        "mean_abs_delta": mean_abs_delta(delta),
        "D_PoV_cover": pov_global_score(cover),
        "D_PoV_stego": pov_global_score(stego),
        "D_PoV_diff": int(pov_global_score(stego) - pov_global_score(cover)),
    }

    # delta histogram counts for -1,0,+1 (robustly handles others)
    dh = delta_histogram(delta)
    row["delta_count_-1"] = int(dh.get(-1, 0))
    row["delta_count_0"] = int(dh.get(0, 0))
    row["delta_count_+1"] = int(dh.get(1, 0))

    if extra:
        for k, v in extra.items():
            # avoid overwriting core keys silently
            if k in row:
                raise KeyError(f"extra key '{k}' conflicts with core schema")
            row[k] = v

    return row
