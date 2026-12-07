"""Polar debug plot for a DOA spatial spectrum."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")  # headless-safe; caller can still show a returned Figure interactively
import matplotlib.pyplot as plt
import numpy as np

from .config import AZIMUTH_GRID_DEG


def plot_polar_spectrum(
    spectrum: np.ndarray,
    azimuth_grid_deg: np.ndarray = AZIMUTH_GRID_DEG,
    peaks: Optional[List[Dict[str, float]]] = None,
    target_deg: Optional[Union[float, Sequence[float]]] = None,
    selected_deg: Optional[float] = None,
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
):
    """Plot `P(theta)` on a polar axis with peak/target/selected overlays.

    Args:
        spectrum: `(360,)` spectrum values (normalized/smoothed or raw).
        azimuth_grid_deg: degree grid matching `spectrum`.
        peaks: candidates from `peak_detection.find_doa_peaks`, drawn as red dots.
        target_deg: requested target direction(s) (dashed line(s)).
        selected_deg: the DOA actually chosen for the separator (green line), if any.
        title: plot title.
        save_path: if given, saves the figure to this path (parent dirs created) and closes it.

    Returns:
        The `matplotlib.figure.Figure` (already saved/closed if `save_path` was given).
    """
    theta_rad = np.deg2rad(azimuth_grid_deg)
    # close the circle so the plotted curve doesn't leave a visible gap at 0/360.
    theta_plot = np.concatenate([theta_rad, theta_rad[:1]])
    spectrum_plot = np.concatenate([spectrum, spectrum[:1]])

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)

    ax.plot(theta_plot, spectrum_plot, color="tab:blue", lw=1.5, label="Spatial Spectrum P(θ)")

    if peaks:
        peak_theta = np.deg2rad([p["theta"] for p in peaks])
        peak_score = [p["score"] for p in peaks]
        ax.scatter(peak_theta, peak_score, color="red", zorder=5, label="Detected DOAs")

    if target_deg is not None:
        targets = [target_deg] if np.isscalar(target_deg) else list(target_deg)
        for i, t in enumerate(targets):
            ax.plot(
                [np.deg2rad(t), np.deg2rad(t)],
                [0, 1.0],
                color="black",
                ls="--",
                lw=1.5,
                label="target" if i == 0 else None,
            )

    if selected_deg is not None:
        ax.plot(
            [np.deg2rad(selected_deg), np.deg2rad(selected_deg)],
            [0, 1.0],
            color="green",
            lw=2,
            label="selected",
        )

    ax.set_ylim(0, 1.05)
    if title:
        ax.set_title(title)

    # Figure-level (not axes-level) legend, centered below the plot: keeps the polar circle
    # itself centered/symmetric in the figure instead of getting squeezed sideways to make room
    # for a legend box next to it.
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=min(len(labels), 4),
            fontsize=9,
            frameon=True,
        )
    fig.subplots_adjust(top=0.90, bottom=0.16)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)

    return fig
