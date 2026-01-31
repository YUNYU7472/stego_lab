from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image


SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def sha1_short(path: Path, n: int = 10) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def list_images_recursive(root: Path) -> List[Path]:
    files: List[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            files.append(p)
    files.sort()
    return files


def center_crop(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    if w < size or h < size:
        # if smaller, we will resize later; still crop after resize
        return img
    left = (w - size) // 2
    top = (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def ensure_uint8_gray(img: Image.Image) -> Image.Image:
    # Convert to grayscale 8-bit
    # "L" is 8-bit pixels, black and white
    return img.convert("L")


def resize_policy(img: Image.Image, size: Optional[int], policy: str) -> Image.Image:
    """
    policy:
      - "none": keep original size
      - "short": resize so that min(w,h)=size, keep aspect
      - "square": resize to (size,size) directly
      - "crop_square": resize so min(w,h)>=size, then center crop to size
    """
    if size is None:
        return img
    if policy == "none":
        return img

    w, h = img.size
    if policy == "short":
        s = min(w, h)
        if s == size:
            return img
        scale = size / float(s)
        nw = int(round(w * scale))
        nh = int(round(h * scale))
        return img.resize((nw, nh), resample=Image.BICUBIC)

    if policy == "square":
        return img.resize((size, size), resample=Image.BICUBIC)

    if policy == "crop_square":
        # First scale so min side >= size, then crop
        s = min(w, h)
        if s < size:
            scale = size / float(s)
            nw = int(round(w * scale))
            nh = int(round(h * scale))
            img = img.resize((nw, nh), resample=Image.BICUBIC)
        # now crop if needed
        return center_crop(img, size)

    raise ValueError(f"Unknown resize policy: {policy}")


def save_png_uint8(img_L: Image.Image, out_path: Path) -> None:
    # Ensure no palette, no alpha; save as lossless PNG
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img_L.save(out_path, format="PNG", optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Preprocess raw images into grayscale uint8 PNGs for stego_lab.",
    )
    ap.add_argument("--raw_dir", type=str, default="data/raw_images", help="Input raw images directory (recursive).")
    ap.add_argument("--out_dir", type=str, default="data/processed_images", help="Output directory for processed PNGs.")
    ap.add_argument("--size", type=int, default=512, help="Target size (used by resize policy).")
    ap.add_argument(
        "--resize",
        type=str,
        default="crop_square",
        choices=["none", "short", "square", "crop_square"],
        help="Resize policy: none|short|square|crop_square.",
    )
    ap.add_argument("--limit", type=int, default=0, help="Process only first N images (0 means all).")
    ap.add_argument("--seed", type=int, default=2026, help="Seed for optional random sampling (future-proof).")
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing processed images if they already exist.",
    )
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not raw_dir.exists():
        raise FileNotFoundError(f"raw_dir does not exist: {raw_dir.resolve()}")

    files = list_images_recursive(raw_dir)
    if not files:
        raise FileNotFoundError(
            f"No images found under: {raw_dir.resolve()}\n"
            f"Supported extensions: {sorted(SUPPORTED_EXTS)}"
        )

    if args.limit and args.limit > 0:
        files = files[: args.limit]

    manifest_path = out_dir / "manifest.csv"
    rows = []

    print(f"[INFO] Raw dir: {raw_dir.resolve()}")
    print(f"[INFO] Out dir: {out_dir.resolve()}")
    print(f"[INFO] Found {len(files)} images to process.")
    print(f"[INFO] Resize policy: {args.resize}, size={args.size}")

    for i, src in enumerate(files, 1):
        rel = src.relative_to(raw_dir)
        # stable id based on relative path + hash (avoid name collisions)
        stem = src.stem
        h10 = sha1_short(src)
        image_id = f"{stem}_{h10}.png"
        dst = out_dir / image_id

        if dst.exists() and not args.overwrite:
            # still record manifest info (read existing)
            img = Image.open(dst).convert("L")
            w, h = img.size
            rows.append({
                "image_id": image_id,
                "src_relpath": str(rel).replace("\\", "/"),
                "dst_filename": image_id,
                "width": w,
                "height": h,
                "note": "skipped_exists",
            })
            continue

        img = Image.open(src)
        img = ensure_uint8_gray(img)
        img = resize_policy(img, args.size, args.resize)

        # final safety: enforce uint8 grayscale array
        arr = np.array(img, dtype=np.uint8)
        if arr.ndim != 2:
            raise RuntimeError(f"Processed image is not 2-D grayscale: {src}")
        img = Image.fromarray(arr, mode="L")

        save_png_uint8(img, dst)
        w, h = img.size

        rows.append({
            "image_id": image_id,
            "src_relpath": str(rel).replace("\\", "/"),
            "dst_filename": image_id,
            "width": w,
            "height": h,
            "note": "",
        })

        if i % 20 == 0 or i == len(files):
            print(f"[INFO] Processed {i}/{len(files)}")

    # write manifest
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "src_relpath", "dst_filename", "width", "height", "note"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"[OK] Wrote manifest: {manifest_path.resolve()}")
    print(f"[OK] Processed images ready in: {out_dir.resolve()}")
    print("[NEXT] Run experiment: python main.py --config config/default.yaml")


if __name__ == "__main__":
    main()
