from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from methods.registry import get_method


def load_gray(path: Path) -> np.ndarray:
    img = Image.open(path).convert("L")
    return np.array(img, dtype=np.uint8)


def save_gray(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path, format="PNG", optimize=True)


def ensure_uint8(a: np.ndarray) -> np.ndarray:
    if a.dtype != np.uint8:
        a = a.astype(np.uint8)
    return a


def pick_roi(cover: np.ndarray, size: int = 128) -> Tuple[int, int, int, int]:
    """Pick a deterministic ROI near image center."""
    h, w = cover.shape
    size = min(size, h, w)
    y0 = max((h - size) // 2, 0)
    x0 = max((w - size) // 2, 0)
    return y0, x0, size, size


def plot_roi_triplet(cover: np.ndarray, stego: np.ndarray, out_path: Path, roi_size: int = 128) -> None:
    y0, x0, rh, rw = pick_roi(cover, roi_size)
    c = cover[y0:y0+rh, x0:x0+rw]
    s = stego[y0:y0+rh, x0:x0+rw]
    diff = np.abs(s.astype(np.int16) - c.astype(np.int16)).astype(np.uint8)

    plt.figure(figsize=(10, 3.2))
    for i, (img, title) in enumerate([(c, "Cover ROI"), (s, "Stego ROI"), (diff, "|Stego-Cover| ROI")], 1):
        ax = plt.subplot(1, 3, i)
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_mask(mask: np.ndarray, out_path: Path) -> None:
    plt.figure()
    plt.imshow(mask.astype(np.uint8) * 255, cmap="gray", vmin=0, vmax=255)
    plt.title("Modification mask M = 1[e≠0]")
    plt.axis("off")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_hist_compare(cover: np.ndarray, stego: np.ndarray, out_path: Path) -> None:
    hc = np.bincount(cover.reshape(-1), minlength=256)
    hs = np.bincount(stego.reshape(-1), minlength=256)

    plt.figure()
    plt.plot(hc, label="Cover")
    plt.plot(hs, label="Stego")
    plt.title("Histogram comparison (Cover vs Stego)")
    plt.xlabel("Gray value")
    plt.ylabel("Count")
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_pov_delta_bars(img: np.ndarray, out_path: Path, title: str) -> None:
    h = np.bincount(img.reshape(-1), minlength=256)
    even = h[0::2]
    odd = h[1::2]
    delta = np.abs(even - odd)

    plt.figure(figsize=(10, 3.2))
    plt.bar(np.arange(128), delta)
    plt.title(title)
    plt.xlabel("t (pair index)")
    plt.ylabel("Δ_t = |h(2t)-h(2t+1)|")
    plt.grid(True, axis="y", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def alpha_to_k(alpha: float, n_pixels: int, method_name: str) -> int:
    k = int(round(alpha * n_pixels))
    k = max(k, 1)
    k = min(k, n_pixels)
    if method_name == "lsbm_revisited":
        if k % 2 == 1:
            k -= 1
        if k < 2:
            k = 2
    return k


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate sample visuals (ROI/diff/mask/hist/PoV) for one image and all methods.")
    ap.add_argument("--image", type=str, default="", help="Image filename under data/processed_images (default: first in folder).")
    ap.add_argument("--alpha", type=float, default=0.20, help="Embedding rate alpha used to produce sample stego images.")
    ap.add_argument("--seed", type=int, default=2026, help="Random seed for embedding positions/message.")
    ap.add_argument("--roi", type=int, default=128, help="ROI square size.")
    ap.add_argument("--out_dir", type=str, default="output/figures", help="Where to write figures.")
    args = ap.parse_args()

    data_dir = Path("data/processed_images")
    if args.image:
        img_path = data_dir / args.image
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")
    else:
        candidates = sorted([p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"])
        if not candidates:
            raise FileNotFoundError(f"No PNG images found in: {data_dir.resolve()}")
        img_path = candidates[0]

    cover = load_gray(img_path)
    n_pixels = int(cover.size)
    rng = np.random.default_rng(args.seed)

    # fixed shuffled positions for comparability across methods
    positions = np.arange(n_pixels, dtype=np.int64)
    rng.shuffle(positions)

    methods = ["lsbr", "lsbm", "lsbm_revisited", "emd"]

    out_base = Path(args.out_dir) / f"samples_{img_path.stem}_alpha_{args.alpha:.2f}"
    out_base.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Using image: {img_path.name} shape={cover.shape}")
    print(f"[INFO] Output folder: {out_base.resolve()}")

    for m in methods:
        k = alpha_to_k(args.alpha, n_pixels, m)
        msg_rng = np.random.default_rng(args.seed + hash((img_path.name, m, args.alpha)) % (2**31 - 1))
        msg = msg_rng.integers(0, 2, size=k, dtype=np.uint8)

        method = get_method(m)
        res = method.embed(cover=cover, message_bits=msg, rng=msg_rng, positions=positions)

        # save stego for traceability
        save_gray(res.stego, out_base / f"{m}_stego.png")

        # 1) ROI/diff triplet
        plot_roi_triplet(cover, res.stego, out_base / f"{m}_roi_triplet.png", roi_size=args.roi)

        # 2) mask
        plot_mask(res.mask, out_base / f"{m}_mask.png")

        # 3) histogram compare
        plot_hist_compare(cover, res.stego, out_base / f"{m}_hist_compare.png")

        # 4) PoV delta bars (cover and stego)
        plot_pov_delta_bars(cover, out_base / f"{m}_pov_delta_cover.png", title=f"PoV Δ_t (Cover) — {m}")
        plot_pov_delta_bars(res.stego, out_base / f"{m}_pov_delta_stego.png", title=f"PoV Δ_t (Stego) — {m}")

        print(f"[OK] {m}: wrote sample visuals")

    print("[DONE] Sample visuals generated.")


if __name__ == "__main__":
    main()
