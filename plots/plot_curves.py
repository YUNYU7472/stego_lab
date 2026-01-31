from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt

from ._utils import (
    out_fig_dir,
    read_agg,
    get_first_n_images,
    build_2x2_figure,
    get_y_limits_for_metric,
)


DEFAULT_METHOD_ORDER = ["lsbr", "lsbm", "lsbm_revisited", "emd"]


def plot_metric_quad(
    df,
    *,
    image_ids: List[str],
    metric_mean: str,
    metric_std: Optional[str],
    methods: List[str],
    title_base: str,
    y_label: str,
    out_name: str,
) -> Path:
    """Plot a metric on a 2x2 quad figure, one image_id per subplot."""
    fig_dir = out_fig_dir()
    out_path = fig_dir / out_name
    
    # Compute shared y-limits across all images and methods for fair comparison
    y_min, y_max = get_y_limits_for_metric(df, metric_mean, image_ids, methods)
    
    fig, axes = build_2x2_figure(figsize=(14, 10), dpi=300)
    
    # Collect line handles and labels for a single shared legend
    handles_list = []
    labels_list = []
    
    for idx, image_id in enumerate(image_ids):
        ax = axes[idx]
        sub = df[df["image_id"] == image_id].copy()
        
        for m in methods:
            s = sub[sub["method"] == m].sort_values("alpha")
            if s.empty:
                continue
            x = s["alpha"].to_numpy()
            y = s[metric_mean].to_numpy()
            line, = ax.plot(x, y, marker="o", label=m, linewidth=2, markersize=5)
            
            # Collect the first occurrence of each method for the legend
            if m not in labels_list:
                handles_list.append(line)
                labels_list.append(m)
            
            if metric_std and metric_std in s.columns:
                yerr = s[metric_std].to_numpy()
                ax.errorbar(x, y, yerr=yerr, fmt="none", capsize=3, alpha=0.6)
        
        # Configure subplot
        ax.set_title(f"{image_id}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Embedding rate α", fontsize=10)
        ax.set_ylabel(y_label, fontsize=10)
        ax.set_ylim(y_min, y_max)
        ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
    
    # Figure-level title
    fig.suptitle(title_base, fontsize=13, fontweight="bold", y=0.995)
    
    # Single shared legend outside the grid
    fig.legend(
        handles_list, labels_list,
        loc="lower center",
        ncol=len(methods),
        bbox_to_anchor=(0.5, -0.02),
        fontsize=10,
        frameon=True
    )
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.99])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def parse_args():
    ap = argparse.ArgumentParser(description="Plot curves (2x2 quad) from output/results_agg.csv into output/figures/")
    ap.add_argument("--image_id", type=str, default="", help="(Ignored in quad mode) Which image_id to plot (default: first).")
    ap.add_argument("--methods", type=str, default=",".join(DEFAULT_METHOD_ORDER), help="Comma-separated methods order.")
    return ap.parse_args()


def main():
    args = parse_args()
    df = read_agg()
    image_ids = get_first_n_images(df, n=4)
    
    if not image_ids:
        raise ValueError("No images found in results_agg.csv")
    
    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]

    plot_metric_quad(
        df,
        image_ids=image_ids,
        metric_mean="d_modification_rate_mean",
        metric_std="d_modification_rate_std",
        methods=methods,
        title_base="Modification rate d vs α",
        y_label="d = R / n",
        out_name="curve_d_vs_alpha.png",
    )

    plot_metric_quad(
        df,
        image_ids=image_ids,
        metric_mean="eta_efficiency_mean",
        metric_std="eta_efficiency_std",
        methods=methods,
        title_base="Embedding efficiency η vs α",
        y_label="η = payload_bits / R",
        out_name="curve_eta_vs_alpha.png",
    )

    plot_metric_quad(
        df,
        image_ids=image_ids,
        metric_mean="D_PoV_diff_mean",
        metric_std="D_PoV_diff_std",
        methods=methods,
        title_base="PoV difference D_PoV(stego)-D_PoV(cover) vs α",
        y_label="D_PoV_diff",
        out_name="curve_povdiff_vs_alpha.png",
    )

    plot_metric_quad(
        df,
        image_ids=image_ids,
        metric_mean="mean_abs_delta_mean",
        metric_std="mean_abs_delta_std",
        methods=methods,
        title_base="Mean |Δ| vs α",
        y_label="E[|Δ|]",
        out_name="curve_meanabsdelta_vs_alpha.png",
    )

    fig_dir = out_fig_dir()
    print(f"[OK] Quad curves saved into: {fig_dir.resolve()}")
    print(" - curve_d_vs_alpha.png (2×2 quad)")
    print(" - curve_eta_vs_alpha.png (2×2 quad)")
    print(" - curve_povdiff_vs_alpha.png (2×2 quad)")
    print(" - curve_meanabsdelta_vs_alpha.png (2×2 quad)")


if __name__ == "__main__":
    main()
