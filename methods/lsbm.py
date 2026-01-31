from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from .base import EmbedResult, compute_mask_delta, normalize_positions, validate_cover_image, validate_message_bits


@dataclass
class LSBM:
    """LSB Matching (LSBM) steganography for grayscale uint8 images.

    Embedding rule (per selected pixel):
    - If LSB(x) == m: keep x
    - Else: modify by +1 or -1 (chosen at random) so that the new LSB matches m.

    Boundary handling (saturation-safe):
    - If x == 0, we can only do +1.
    - If x == 255, we can only do -1.
    - Otherwise choose +/- with equal probability.

    Notes
    -----
    - This implementation only changes the pixel value by at most 1.
    - We do not "skip" boundary pixels; instead we force the only valid direction.
      This keeps the effective payload equal to the requested message length.
    """
    name: str = "lsbm"

    def embed(
        self,
        cover: np.ndarray,
        message_bits: np.ndarray,
        rng: np.random.Generator,
        *,
        positions: Optional[np.ndarray] = None,
        **params: Any,
    ) -> EmbedResult:
        validate_cover_image(cover)
        k = validate_message_bits(message_bits)
        pos = normalize_positions(cover, positions)

        if k > pos.size:
            raise ValueError(f"message too long: k={k} > available positions={pos.size}")

        stego = cover.copy()
        flat = stego.reshape(-1)

        use_pos = pos[:k]
        bits = message_bits.astype(np.uint8, copy=False)

        x = flat[use_pos]
        cur_lsb = x & 1
        need_change = cur_lsb != bits

        # delta per used position, int16 for safe +/-1 arithmetic
        delta_used = np.zeros_like(x, dtype=np.int16)

        idx = np.where(need_change)[0]
        if idx.size > 0:
            x_need = x[idx]

            at0 = x_need == 0
            at255 = x_need == 255
            mid = ~(at0 | at255)

            delta_need = np.empty_like(x_need, dtype=np.int16)
            delta_need[at0] = 1
            delta_need[at255] = -1

            if np.any(mid):
                rnd = rng.integers(0, 2, size=int(mid.sum()), dtype=np.int8)
                rnd = (rnd * 2 - 1).astype(np.int16)  # 0->-1, 1->+1
                delta_need[mid] = rnd

            delta_used[idx] = delta_need

            new_vals = (x.astype(np.int16) + delta_used).clip(0, 255).astype(np.uint8)
            flat[use_pos] = new_vals

            # Sanity check for modified positions
            new_lsb = flat[use_pos[idx]] & 1
            if not np.all(new_lsb == bits[idx]):
                raise RuntimeError("LSBM internal error: LSB does not match after modification.")

        mask, delta_full = compute_mask_delta(cover, stego)

        meta: Dict[str, Any] = {
            "k_requested": int(k),
            "k_embedded": int(k),
            "positions_used": int(k),
            "positions_policy": "first-k",
            "changed_count": int(need_change.sum()),
            "forced_plus1_at0": int(((x == 0) & need_change).sum()),
            "forced_minus1_at255": int(((x == 255) & need_change).sum()),
        }

        return EmbedResult(
            stego=stego,
            mask=mask,
            delta=delta_full,
            payload_bits=int(k),
            meta=meta,
        )
