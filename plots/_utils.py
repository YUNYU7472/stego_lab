from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def read_agg(path: str | Path = "output/results_agg.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df["method"] = df["method"].astype(str).str.lower()
    return df


def out_fig_dir(base: str | Path = "output/figures") -> Path:
    p = Path(base)
    ensure_dir(p)
    return p


def pick_image(df: pd.DataFrame, image_id: Optional[str] = None) -> str:
    if image_id:
        if image_id not in set(df["image_id"].unique()):
            raise ValueError(f"image_id not found in results_agg.csv: {image_id}")
        return image_id
    return sorted(df["image_id"].unique().tolist())[0]


def get_first_n_images(df: pd.DataFrame, n: int = 4) -> List[str]:
    """Get first N unique image_ids (sorted), or all if fewer than N exist."""
    all_ids = sorted(df["image_id"].unique().tolist())
    return all_ids[:min(n, len(all_ids))]


def build_2x2_figure(figsize: Tuple[float, float] = (14, 10), dpi: int = 300) -> Tuple[plt.Figure, list]:
    """Create a 2x2 subplot figure with high resolution.
    
    Returns:
        (fig, axes) where axes is a flat list of 4 Axes objects.
    """
    fig, ax_grid = plt.subplots(2, 2, figsize=figsize, dpi=dpi)
    axes = ax_grid.flatten()
    return fig, axes


def get_y_limits_for_metric(
    df: pd.DataFrame, metric_col: str, image_ids: List[str], methods: List[str]
) -> Tuple[float, float]:
    """Compute global y-limits (min, max) for a metric across images and methods.
    
    This allows all subplots to use the same y-axis scale for fair comparison.
    """
    subset = df[df["image_id"].isin(image_ids) & df["method"].isin(methods)]
    if subset.empty or metric_col not in subset.columns:
        return 0.0, 1.0
    col_data = subset[metric_col].dropna()
    if col_data.empty:
        return 0.0, 1.0
    y_min = float(col_data.min())
    y_max = float(col_data.max())
    # Add small margin for readability
    margin = (y_max - y_min) * 0.05
    return y_min - margin, y_max + margin
