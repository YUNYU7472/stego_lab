from __future__ import annotations

import argparse

import matplotlib.pyplot as plt

from ._utils import out_fig_dir, read_agg, get_first_n_images, build_2x2_figure


def parse_args():
    ap = argparse.ArgumentParser(description="Plot PoV diff bars (2x2 quad) at a chosen alpha.")
    ap.add_argument("--image_id", type=str, default="", help="(Ignored in quad mode) Which image_id to use (default: first).")
    ap.add_argument("--alpha", type=float, default=0.20, help="Which alpha to plot as bars (default: 0.20).")
    ap.add_argument("--methods", type=str, default="lsbr,lsbm,lsbm_revisited,emd", help="Comma-separated methods.")
    return ap.parse_args()


def main():
    args = parse_args()
    df = read_agg()
    image_ids = get_first_n_images(df, n=4)
    
    if not image_ids:
        raise ValueError("No images found in results_agg.csv")
    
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
    all_vals = []
    for img_id in image_ids:
        sub = df[(df["image_id"] == img_id) & (df["alpha"].round(6) == round(actual_alpha, 6))]
        for m in methods:
            s = sub[sub["method"] == m]
            if not s.empty and "D_PoV_diff_mean" in s.columns:
                all_vals.append(float(s["D_PoV_diff_mean"].iloc[0]))
    
    y_min = min(all_vals) if all_vals else 0.0
    y_max = max(all_vals) if all_vals else 1.0
    margin = (y_max - y_min) * 0.1
    y_min -= margin
    y_max += margin
    
    for idx, image_id in enumerate(image_ids):
        ax = axes[idx]
        sub = df[(df["image_id"] == image_id) & (df["alpha"].round(6) == round(actual_alpha, 6))].copy()
        
        vals = []
        errs = []
        labels = []
        for m in methods:
            s = sub[sub["method"] == m]
            if s.empty:
                continue
            labels.append(m)
            vals.append(float(s["D_PoV_diff_mean"].iloc[0]))
            errs.append(float(s["D_PoV_diff_std"].iloc[0]) if "D_PoV_diff_std" in s.columns else 0.0)
        
        ax.bar(labels, vals, yerr=errs, capsize=4, alpha=0.7)
        ax.set_title(f"{image_id}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Method", fontsize=10)
        ax.set_ylabel("D_PoV_diff (mean ± std)", fontsize=10)
        ax.set_ylim(y_min, y_max)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.7)
    
    # Figure-level title
    fig.suptitle(f"PoV difference at α={actual_alpha:.4f}", fontsize=13, fontweight="bold", y=0.995)
    
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    
    out_path = out_fig_dir() / f"bar_povdiff_alpha_{actual_alpha:.2f}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Saved: {out_path.resolve()}")


if __name__ == "__main__":
    main()
