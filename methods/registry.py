from __future__ import annotations

from .lsbr import LSBR
from .lsbm import LSBM
from .lsbm_revisited import LSBMRevisited
from .emd import EMD

_REGISTRY = {
    "lsbr": LSBR,
    "lsbm": LSBM,
    "lsbm_revisited": LSBMRevisited,
    "emd": EMD,
}

def list_methods():
    return sorted(_REGISTRY.keys())

def get_method(name: str, **kwargs):
    key = name.strip().lower()
    if key not in _REGISTRY:
        raise KeyError(f"Unknown method '{name}'. Available: {list_methods()}")
    return _REGISTRY[key](**kwargs)
