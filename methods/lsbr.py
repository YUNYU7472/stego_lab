from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from .base import EmbedResult, compute_mask_delta, normalize_positions, validate_cover_image, validate_message_bits


@dataclass
class LSBR:
    """LSB Replacement (LSBR) for grayscale uint8 images."""
    name: str = "lsbr"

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

        cur_lsb = flat[use_pos] & 1
        need_flip = cur_lsb != bits
        flat[use_pos[need_flip]] ^= 1  # toggle LSB

        mask, delta = compute_mask_delta(cover, stego)
        meta: Dict[str, Any] = {
            "k_requested": int(k),
            "k_embedded": int(k),
            "positions_used": int(k),
            "positions_policy": "first-k",
            "flipped_count": int(need_flip.sum()),
        }
        return EmbedResult(stego=stego, mask=mask, delta=delta, payload_bits=int(k), meta=meta)
