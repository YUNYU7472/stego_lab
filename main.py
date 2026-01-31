from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image

from methods.registry import get_method, list_methods
from metrics.pack import pack_metrics


def load_config(path: Path) -> Dict[str, Any]:
    """Load YAML config if PyYAML exists; otherwise fallback to JSON."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
        cfg = yaml.safe_load(text)
        if not isinstance(cfg, dict):
            raise ValueError("Config must be a mapping/dict at top level.")
        return cfg
    except ModuleNotFoundError:
        cfg = json.loads(text)
        if not isinstance(cfg, dict):
            raise ValueError("Config must be a JSON object/dict.")
        return cfg


def dump_config_snapshot(cfg: Dict[str, Any], out_path: Path) -> None:
    """Write config snapshot (YAML preferred, JSON fallback)."""
    try:
        import yaml  # type: ignore
        out_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    except ModuleNotFoundError:
        out_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def iter_images(data_dir: Path, exts: List[str]) -> Iterable[Tuple[str, np.ndarray]]:
    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir does not exist: {data_dir}")
    exts_lc = {e.lower() for e in exts}
    for p in sorted(data_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in exts_lc:
            img = Image.open(p).convert("L")
            arr = np.array(img, dtype=np.uint8)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2-D grayscale image, got shape={arr.shape} for {p.name}")
            yield p.name, arr


def make_message_bits(rng: np.random.Generator, k: int) -> np.ndarray:
    return rng.integers(0, 2, size=k, dtype=np.uint8)


def adjust_k_for_method(method_name: str, k: int) -> int:
    if method_name == "lsbm_revisited":
        return k if (k % 2 == 0) else (k - 1)
    return k


def alpha_to_k(alpha: float, n_pixels: int, method_name: str) -> int:
    k = int(round(alpha * n_pixels))
    k = max(k, 1)
    k = min(k, n_pixels)
    k = adjust_k_for_method(method_name, k)
    if method_name == "lsbm_revisited" and k < 2:
        k = 2
    return k


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No rows to write.")
    header = list(rows[0].keys())
    for r in rows[1:]:
        for k in r.keys():
            if k not in header:
                header.append(k)

    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def aggregate_rows(rows: List[Dict[str, Any]], group_keys: List[str]) -> List[Dict[str, Any]]:
    """Aggregate numeric columns by mean/std over groups."""

    if not rows:
        return []

    def is_number(x: Any) -> bool:
        return isinstance(x, (int, float, np.integer, np.floating)) and not (
            isinstance(x, float) and math.isnan(x)
        )

    sample = rows[0]
    num_cols = [k for k, v in sample.items() if k not in group_keys and is_number(v)]

    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for r in rows:
        key = tuple(r.get(k, "") for k in group_keys)
        groups.setdefault(key, []).append(r)

    out_rows: List[Dict[str, Any]] = []
    for key, items in groups.items():
        out: Dict[str, Any] = {k: v for k, v in zip(group_keys, key)}
        out["count"] = len(items)
        for c in num_cols:
            vals = [float(it[c]) for it in items if is_number(it.get(c))]
            out[c + "_mean"] = float(np.mean(vals)) if vals else float("nan")
            out[c + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out_rows.append(out)

    out_rows.sort(key=lambda d: tuple(d.get(k, "") for k in group_keys))
    return out_rows


def run(cfg: Dict[str, Any]) -> None:
    seed = int(cfg.get("seed", 2026))
    rng = np.random.default_rng(seed)

    alpha_list = [float(x) for x in cfg.get("alpha_list", [0.1, 0.2])]
    repeat = int(cfg.get("repeat", 5))
    method_names = [str(x).lower() for x in cfg.get("methods", ["lsbr", "lsbm", "lsbm_revisited", "emd"])]

    avail = set(list_methods())
    for m in method_names:
        if m not in avail:
            raise KeyError(f"Unknown method '{m}'. Available: {sorted(avail)}")

    shuffle_positions = bool(cfg.get("shuffle_positions", True))
    data_dir = Path(cfg.get("data_dir", "data/processed_images"))
    exts = list(cfg.get("extensions", [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]))

    out_dir = Path(cfg.get("output_dir", "output"))
    out_dir.mkdir(parents=True, exist_ok=True)

    dump_config_snapshot(cfg, out_dir / str(cfg.get("config_snapshot", "config_snapshot.yaml")))

    long_rows: List[Dict[str, Any]] = []

    for image_id, cover in iter_images(data_dir, exts):
        n_pixels = int(cover.size)
        all_pos = np.arange(n_pixels, dtype=np.int64)

        for alpha in alpha_list:
            for method_name in method_names:
                method = get_method(method_name)

                for rep in range(repeat):
                    rng_rep = np.random.default_rng(seed + (hash((image_id, alpha, method_name, rep)) & 0x7FFFFFFF))

                    pos = all_pos
                    if shuffle_positions:
                        pos = pos.copy()
                        rng_rep.shuffle(pos)

                    k = alpha_to_k(alpha, n_pixels, method_name)
                    msg = make_message_bits(rng_rep, k)

                    res = method.embed(cover=cover, message_bits=msg, rng=rng_rep, positions=pos)

                    row = pack_metrics(
                        cover=cover,
                        stego=res.stego,
                        mask=res.mask,
                        delta=res.delta,
                        payload_bits=res.payload_bits,
                        alpha=alpha,
                        method=method_name,
                        image_id=image_id,
                        extra={
                            "repeat_id": rep,
                            **{f"meta_{kk}": vv for kk, vv in res.meta.items()},
                        },
                    )
                    long_rows.append(row)

    results_long = out_dir / str(cfg.get("results_long", "results_long.csv"))
    write_csv(results_long, long_rows)

    results_agg = out_dir / str(cfg.get("results_agg", "results_agg.csv"))
    agg_rows = aggregate_rows(long_rows, group_keys=["image_id", "method", "alpha"])
    if agg_rows:
        write_csv(results_agg, agg_rows)

    print(f"[OK] Wrote: {results_long}")
    if agg_rows:
        print(f"[OK] Wrote: {results_agg}")
    print(f"[OK] Snapshot: {out_dir / str(cfg.get('config_snapshot', 'config_snapshot.yaml'))}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="stego_lab experiment runner (single-run overwrite mode).")
    ap.add_argument("--config", type=str, default="config/default.yaml", help="Path to YAML/JSON config.")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = load_config(Path(args.config))
    run(cfg)
