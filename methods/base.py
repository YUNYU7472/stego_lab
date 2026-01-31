from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, Tuple

import numpy as np


@dataclass(frozen=True)
class EmbedResult:
    """Result returned by a steganography embedding method."""

    stego: np.ndarray
    mask: np.ndarray
    delta: np.ndarray
    payload_bits: int
    meta: Dict[str, Any]


class StegoMethod(Protocol):
    """Unified interface for all steganography methods in this project."""

    name: str

    def embed(
        self,
        cover: np.ndarray,
        message_bits: np.ndarray,
        rng: np.random.Generator,
        *,
        positions: Optional[np.ndarray] = None,
        **params: Any,
    ) -> EmbedResult:
        ...


def validate_cover_image(cover: np.ndarray) -> Tuple[int, int]:
    """Validate cover image format and return (H, W)."""
    if not isinstance(cover, np.ndarray):
        raise TypeError("cover must be a numpy.ndarray")
    if cover.ndim != 2:
        raise ValueError(f"cover must be a 2-D grayscale image, got shape={cover.shape}")
    if cover.dtype != np.uint8:
        raise ValueError(f"cover dtype must be uint8, got {cover.dtype}")
    h, w = cover.shape
    if h <= 0 or w <= 0:
        raise ValueError(f"invalid cover shape={cover.shape}")
    return h, w


def validate_message_bits(message_bits: np.ndarray) -> int:
    """Validate message bits and return length k."""
    if not isinstance(message_bits, np.ndarray):
        raise TypeError("message_bits must be a numpy.ndarray")
    if message_bits.ndim != 1:
        raise ValueError("message_bits must be a 1-D array")
    if message_bits.size == 0:
        raise ValueError("message_bits must be non-empty")
    vals = np.unique(message_bits.astype(np.int8, copy=False))
    if np.any((vals != 0) & (vals != 1)):
        raise ValueError("message_bits must contain only 0/1 values")
    return int(message_bits.size)


def normalize_positions(cover: np.ndarray, positions: Optional[np.ndarray]) -> np.ndarray:
    """Normalize positions into a 1-D int array of flat indices."""
    h, w = validate_cover_image(cover)
    n = h * w
    if positions is None:
        return np.arange(n, dtype=np.int64)
    if not isinstance(positions, np.ndarray):
        positions = np.array(positions, dtype=np.int64)
    if positions.ndim != 1:
        raise ValueError("positions must be a 1-D array of indices")
    if positions.size == 0:
        raise ValueError("positions must be non-empty")
    if positions.dtype.kind not in ("i", "u"):
        raise ValueError("positions must be integer indices")
    pos = positions.astype(np.int64, copy=False)
    if np.any(pos < 0) or np.any(pos >= n):
        raise ValueError("positions contain out-of-range indices")
    # stable unique
    _, idx = np.unique(pos, return_index=True)
    pos = pos[np.sort(idx)]
    return pos


def compute_mask_delta(cover: np.ndarray, stego: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute modification mask and delta arrays."""
    validate_cover_image(cover)
    if not isinstance(stego, np.ndarray) or stego.shape != cover.shape or stego.dtype != np.uint8:
        raise ValueError("stego must be uint8 ndarray with same shape as cover")
    delta = stego.astype(np.int16) - cover.astype(np.int16)
    mask = delta != 0
    return mask, delta
