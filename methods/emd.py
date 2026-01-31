from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from .base import (
    EmbedResult,
    compute_mask_delta,
    normalize_positions,
    validate_cover_image,
    validate_message_bits,
)


@dataclass
class EMD:
    """EMD (Exploiting Modification Direction) steganography.

    Each group of k pixels embeds one symbol in Z_m, where m = 2k + 1 by default.
    At most ONE pixel in each group is modified by +1 or -1.

    Definitions
    -----------
    For a group G = (x1, x2, ..., xk):
        f(G) = (x1 + 2*x2 + ... + k*xk) mod m

    Given target symbol s in {0, ..., m-1}, let:
        d = (s - f(G)) mod m

    If d == 0:
        do nothing
    Else:
        if d in {1, ..., k}:
            increase x_d by +1
        else (d in {k+1, ..., 2k}):
            decrease x_{m-d} by -1

    Boundary handling:
        - If required modification is not possible (0 or 255), the group is skipped.

    Notes
    -----
    - message_bits are interpreted as binary stream and packed into symbols.
    - By default: k=2, m=5 (classic EMD).
    """
    name: str = "emd"
    group_size: int = 2
    modulus: Optional[int] = None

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
        bits = message_bits.astype(np.uint8, copy=False)
        validate_message_bits(bits)

        k = int(params.get("group_size", self.group_size))
        m = int(params.get("modulus", self.modulus or (2 * k + 1)))

        if m != 2 * k + 1:
            raise ValueError("This implementation assumes modulus m = 2k + 1.")

        # bits per symbol
        bps = int(np.ceil(np.log2(m)))
        num_symbols = bits.size // bps
        if num_symbols == 0:
            raise ValueError("Not enough bits to form one EMD symbol.")

        # pack bits -> symbols
        symbols = []
        for i in range(num_symbols):
            chunk = bits[i * bps:(i + 1) * bps]
            val = 0
            for bit in chunk:
                val = (val << 1) | int(bit)
            symbols.append(val % m)
        symbols = np.array(symbols, dtype=np.int64)

        pos = normalize_positions(cover, positions)
        needed_positions = num_symbols * k
        if pos.size < needed_positions:
            raise ValueError(
                f"Not enough positions: need {needed_positions}, have {pos.size}"
            )

        stego = cover.copy()
        flat = stego.reshape(-1)

        used_symbols = 0
        skipped_groups = 0
        modified_groups = 0
        boundary_skip_0 = 0
        boundary_skip_255 = 0

        cursor = 0
        for sym in symbols:
            group_pos = pos[cursor:cursor + k]
            cursor += k

            x = flat[group_pos].astype(np.int64)
            weights = np.arange(1, k + 1, dtype=np.int64)
            f = int(np.sum(weights * x) % m)

            d = int((sym - f) % m)
            if d == 0:
                used_symbols += 1
                continue

            if 1 <= d <= k:
                idx = d - 1
                if x[idx] == 255:
                    skipped_groups += 1
                    boundary_skip_255 += 1
                    continue
                flat[group_pos[idx]] = np.uint8(x[idx] + 1)
            else:
                idx = m - d - 1
                if x[idx] == 0:
                    skipped_groups += 1
                    boundary_skip_0 += 1
                    continue
                flat[group_pos[idx]] = np.uint8(x[idx] - 1)

            modified_groups += 1

            # post-check
            y = flat[group_pos].astype(np.int64)
            f_new = int(np.sum(weights * y) % m)
            if f_new != sym:
                raise RuntimeError(
                    f"EMD internal error: constraint not satisfied "
                    f"(target={sym}, got={f_new})"
                )

            used_symbols += 1

        mask, delta_full = compute_mask_delta(cover, stego)

        meta: Dict[str, Any] = {
            "group_size": int(k),
            "modulus": int(m),
            "bits_per_symbol": int(bps),
            "symbols_requested": int(num_symbols),
            "symbols_embedded": int(used_symbols),
            "groups_modified": int(modified_groups),
            "groups_skipped": int(skipped_groups),
            "boundary_skip_0": int(boundary_skip_0),
            "boundary_skip_255": int(boundary_skip_255),
            "positions_consumed": int(cursor),
        }

        return EmbedResult(
            stego=stego,
            mask=mask,
            delta=delta_full,
            payload_bits=int(used_symbols * bps),
            meta=meta,
        )
