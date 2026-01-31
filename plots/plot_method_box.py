from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from ._utils import out_fig_dir, get_first_n_images, build_2x2_figure


def parse_args():
    ap = argparse.ArgumentParser(description="Boxplot of a metric (2x2 quad) across repeats (from results_long.csv).")
    ap.add_argument("--metric", type=str, default="D_PoV_diff", help="Metric column name in results_long.csv.")
    ap.add_argument("--image_id", type=str, default="", help="(Ignored in quad mode) Image id (default: first).")
    ap.add_argument("--alpha", type=float, default=0.20, help="Alpha value.")
    ap.add_argument("--methods", type=str, default="lsbr,lsbm,lsbm_revisited,emd", help="Comma-separated methods.")
    return ap.parse_args()


def main():
    args = parse_args()
    df = pd.read_csv("output/results_long.csv")
    df["method"] = df["method"].astype(str).str.lower()

    image_ids = get_first_n_images(df, n=4)
    
    if not image_ids:
        raise ValueError("No images found in results_long.csv")

    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]

    # Determine actual alpha to use (with fallback to nearest)
    actual_alpha = args.alpha
    sample_image = image_ids[0]
    sub_sample = df[(df["image_id"] == sample_image) & (df["alpha"].round(6) == round(args.alpha, 6))]
    if sub_sample.empty:
        alphas = sorted(df[df["image_id"] == sample_image]["alpha"].unique().tolist())
        actual_alpha = min(alphas, key=lambda a: abs(a - args.alpha))
        print(f"[WARN] alpha={args.alpha} not found; using nearest alpha={actual_alpha}")

    # Create 2x2 quad figure
    fig, axes = build_2x2_figure(figsize=(14, 10), dpi=300)

    # Compute global y-limits for fair comparison
    col = args.metric
    all_vals = []
    for img_id in image_ids:
        sub = df[(df["image_id"] == img_id) & (df["alpha"].round(6) == round(actual_alpha, 6))]
        if col in sub.columns:
            all_vals.extend(sub[col].dropna().tolist())
    
    if all_vals:
        y_min = min(all_vals)
        y_max = max(all_vals)
        margin = (y_max - y_min) * 0.1
        y_min -= margin
        y_max += margin
    else:
        y_min, y_max = 0.0, 1.0
    
    for idx, image_id in enumerate(image_ids):
        ax = axes[idx]
        sub = df[(df["image_id"] == image_id) & (df["alpha"].round(6) == round(actual_alpha, 6))].copy()
        
        if col not in sub.columns:
            ax.text(0.5, 0.5, f"Column '{col}' not found", ha="center", va="center")
            ax.set_title(f"{image_id}", fontsize=11, fontweight="bold")
            continue
        
        data = []
        labels = []
        for m in methods:
            s = sub[sub["method"] == m]
            if s.empty:
                continue
            data.append(s[col].to_numpy())
            labels.append(m)
        
        if data:
            ax.boxplot(data, labels=labels, showmeans=True)
        ax.set_title(f"{image_id}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Method", fontsize=10)
        ax.set_ylabel(col, fontsize=10)
        ax.set_ylim(y_min, y_max)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.7)
    
    # Figure-level title
    fig.suptitle(f"Boxplot: {col} at α={actual_alpha:.4f}", fontsize=13, fontweight="bold", y=0.995)
    
    plt.tight_layout(rect=[0, 0, 1, 0.99])

    out_dir = Path("output/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"box_{args.metric}_alpha_{actual_alpha:.2f}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved: {out_path.resolve()}")


if __name__ == "__main__":
    main()
