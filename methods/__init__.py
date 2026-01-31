"""Steganography methods package.

Each method implements a unified interface defined in :mod:`methods.base`.
"""

from .base import EmbedResult, StegoMethod
from .registry import get_method, list_methods

__all__ = [
    "EmbedResult",
    "StegoMethod",
    "get_method",
    "list_methods",
]
