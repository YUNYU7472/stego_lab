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
class LSBMRevisited:
    """LSB Matching Revisited (LSBMR, Mielikäinen 2006) for grayscale uint8 images.

    Embed 2 bits per pixel-pair while changing at most 1 pixel in each pair.

    Definitions for a pair (x1, x2):
      f1(x1, x2) = LSB(x1)
      f2(x1, x2) = LSB( floor(x1/2) + x2 )  ==  LSB( (x1 >> 1) + x2 )

    Target bits per pair: (m1, m2), we want:
      f1(y1, y2) = m1
      f2(y1, y2) = m2

    Correction strategy (at most 1 pixel change):
      Case 0: (f1,f2) already equals (m1,m2): do nothing
      Case 1: f1 != m1 and f2 == m2:
          change x1 by ±1 to flip LSB(x1) while keeping floor(x1/2) unchanged
          - if x1 even: x1 += 1
          - if x1 odd : x1 -= 1
      Case 2: f1 == m1 and f2 != m2:
          change x2 by ±1 to flip f2 (toggle parity), boundary-safe random direction
      Case 3: f1 != m1 and f2 != m2:
          change x1 by ±1 to flip BOTH f1 and f2 (requires changing floor(x1/2) parity)
          - if x1 even: x1 -= 1   (this changes (x1>>1) by -1, toggling f2)
          - if x1 odd : x1 += 1   (this changes (x1>>1) by +1, toggling f2)
          Boundary issue:
            - if x1 == 0 (even) cannot do -1
            - if x1 == 255 (odd) cannot do +1
          In these rare cases, we "skip" this pair and use the next available pair.

    Notes
    -----
    - message_bits length must be even (2 bits per pair).
    - Default positions is row-major order over all pixels. Pairing is sequential
      over positions: (pos[0],pos[1]), (pos[2],pos[3]), ...
    - If a pair is skipped due to boundary conflict in Case 3, we consume 0 bits for it
      and move on to the next pair. This requires enough available positions.
    """
    name: str = "lsbm_revisited"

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
        if k % 2 != 0:
            raise ValueError("LSBM Revisited requires an even number of message bits (2 bits per pixel-pair).")

        # positions are flat indices
        pos = normalize_positions(cover, positions)
        if pos.size < 2:
            raise ValueError("Not enough positions to embed any bit-pair.")

        num_pairs_target = k // 2

        stego = cover.copy()
        flat = stego.reshape(-1)

        bits = message_bits.astype(np.uint8, copy=False)

        # stats
        used_positions = 0
        used_pairs = 0
        skipped_pairs = 0
        changed_x1_pairs = 0
        changed_x2_pairs = 0
        forced_x2_at0 = 0
        forced_x2_at255 = 0
        boundary_skip_x1_0 = 0
        boundary_skip_x1_255 = 0

        # iterate over candidate pairs in positions
        # pair index over positions: (pos[0],pos[1]), (pos[2],pos[3])...
        pair_cursor = 0
        msg_pair_idx = 0

        while msg_pair_idx < num_pairs_target:
            if (pair_cursor + 1) >= pos.size:
                raise ValueError(
                    "Not enough usable positions to embed all message bits. "
                    "Try providing more pixels/positions or reduce payload."
                )

            p1 = int(pos[pair_cursor])
            p2 = int(pos[pair_cursor + 1])
            pair_cursor += 2
            used_positions += 2

            x1 = int(flat[p1])
            x2 = int(flat[p2])

            m1 = int(bits[2 * msg_pair_idx])
            m2 = int(bits[2 * msg_pair_idx + 1])

            f1 = x1 & 1
            f2 = ((x1 >> 1) + x2) & 1

            # Case 0: already matches
            if (f1 == m1) and (f2 == m2):
                used_pairs += 1
                msg_pair_idx += 1
                continue

            # Case 1: f1 mismatch only -> change x1 to flip LSB without changing (x1>>1)
            if (f1 != m1) and (f2 == m2):
                # even -> +1, odd -> -1 (boundary-safe)
                if (x1 & 1) == 0:
                    x1_new = x1 + 1  # 0..254 -> 1..255
                else:
                    x1_new = x1 - 1  # 1..255 -> 0..254
                flat[p1] = np.uint8(x1_new)
                changed_x1_pairs += 1

            # Case 2: f2 mismatch only -> change x2 by ±1 (toggle parity), boundary-safe
            elif (f1 == m1) and (f2 != m2):
                if x2 == 0:
                    x2_new = 1
                    forced_x2_at0 += 1
                elif x2 == 255:
                    x2_new = 254
                    forced_x2_at255 += 1
                else:
                    direction = int(rng.integers(0, 2)) * 2 - 1  # -1 or +1
                    x2_new = x2 + direction
                flat[p2] = np.uint8(x2_new)
                changed_x2_pairs += 1

            # Case 3: both mismatch -> change x1 to flip both f1 and f2
            else:
                # need: even -> -1 ; odd -> +1
                if (x1 & 1) == 0:
                    # even
                    if x1 == 0:
                        # cannot do -1, skip this pair
                        skipped_pairs += 1
                        boundary_skip_x1_0 += 1
                        continue
                    x1_new = x1 - 1
                else:
                    # odd
                    if x1 == 255:
                        skipped_pairs += 1
                        boundary_skip_x1_255 += 1
                        continue
                    x1_new = x1 + 1

                flat[p1] = np.uint8(x1_new)
                changed_x1_pairs += 1

            # post-check for this pair (ensure constraints satisfied)
            y1 = int(flat[p1])
            y2 = int(flat[p2])
            f1y = y1 & 1
            f2y = ((y1 >> 1) + y2) & 1
            if not ((f1y == m1) and (f2y == m2)):
                raise RuntimeError(
                    "LSBM Revisited internal error: constraints not satisfied after embedding. "
                    f"(x1,x2)=({x1},{x2}), (m1,m2)=({m1},{m2}), (y1,y2)=({y1},{y2}), "
                    f"(f1,f2)->({f1y},{f2y})"
                )

            used_pairs += 1
            msg_pair_idx += 1

        mask, delta_full = compute_mask_delta(cover, stego)

        meta: Dict[str, Any] = {
            "k_requested": int(k),
            "k_embedded": int(k),
            "pairs_target": int(num_pairs_target),
            "pairs_used": int(used_pairs),
            "pairs_skipped": int(skipped_pairs),
            "positions_consumed": int(used_positions),
            "positions_policy": "sequential-pairs",
            "changed_x1_pairs": int(changed_x1_pairs),
            "changed_x2_pairs": int(changed_x2_pairs),
            "forced_x2_at0": int(forced_x2_at0),
            "forced_x2_at255": int(forced_x2_at255),
            "boundary_skip_x1_0": int(boundary_skip_x1_0),
            "boundary_skip_x1_255": int(boundary_skip_x1_255),
        }

        return EmbedResult(
            stego=stego,
            mask=mask,
            delta=delta_full,
            payload_bits=int(k),
            meta=meta,
        )
