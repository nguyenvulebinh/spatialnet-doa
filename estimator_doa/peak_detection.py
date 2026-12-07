"""Normalize, smooth, and peak-pick a NormMUSIC spatial spectrum.

The azimuth grid is circular (0 deg and 359 deg are neighbors), but `scipy.ndimage`/`scipy.signal`
have no built-in notion of that, so both smoothing and peak-finding here explicitly handle the
wraparound instead of silently mishandling (or missing) a peak that straddles the 0/360 boundary.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .config import (
    AZIMUTH_GRID_DEG,
    PEAK_DISTANCE_DEG,
    PEAK_HEIGHT,
    PEAK_PROMINENCE,
    SMOOTH_SIGMA,
)


def normalize_spectrum(spectrum: np.ndarray) -> np.ndarray:
    """Scale `spectrum` so its max value is 1.0 (for thresholding/visualization)."""
    peak = np.max(spectrum)
    if peak <= 0:
        return np.zeros_like(spectrum)
    return spectrum / peak


def smooth_spectrum(spectrum: np.ndarray, sigma: float = SMOOTH_SIGMA) -> np.ndarray:
    """Gaussian-smooth `spectrum` with circular (wrap) boundary conditions."""
    return gaussian_filter1d(spectrum, sigma=sigma, mode="wrap")


def find_doa_peaks(
    spectrum: np.ndarray,
    azimuth_grid_deg: np.ndarray = AZIMUTH_GRID_DEG,
    height: float = PEAK_HEIGHT,
    distance: float = PEAK_DISTANCE_DEG,
    prominence: float = PEAK_PROMINENCE,
) -> List[Dict[str, float]]:
    """Find dominant DOA peaks in a (already normalized+smoothed) circular spectrum.

    Handles the 0/360-degree wraparound by tiling the spectrum three times and running
    `scipy.signal.find_peaks` once, then keeping only peaks that land in the middle copy (so
    every peak sees correct neighboring context on both sides, including across the wrap) and
    mapping their indices back into `[0, n)`.

    Returns:
        Candidates sorted descending by score, e.g.
        `[{"theta": 44.2, "score": 0.91}, {"theta": 133.8, "score": 0.87}]`.
    """
    n = len(spectrum)
    if len(azimuth_grid_deg) != n:
        raise ValueError(
            f"spectrum length ({n}) must match azimuth_grid_deg length ({len(azimuth_grid_deg)})"
        )
    deg_per_bin = 360.0 / n
    distance_bins = max(1, int(round(distance / deg_per_bin)))

    tiled = np.concatenate([spectrum, spectrum, spectrum])
    peak_idx, props = find_peaks(
        tiled, height=height, distance=distance_bins, prominence=prominence
    )

    candidates: List[Dict[str, float]] = []
    for idx, score in zip(peak_idx, props["peak_heights"]):
        if n <= idx < 2 * n:
            theta = float(azimuth_grid_deg[idx - n])
            candidates.append({"theta": theta, "score": float(score)})

    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates


def build_candidates(
    spectrum: np.ndarray,
    azimuth_grid_deg: np.ndarray = AZIMUTH_GRID_DEG,
    sigma: float = SMOOTH_SIGMA,
    height: float = PEAK_HEIGHT,
    distance: float = PEAK_DISTANCE_DEG,
    prominence: float = PEAK_PROMINENCE,
) -> List[Dict[str, float]]:
    """Normalize, smooth, and peak-pick: a sorted candidate list."""
    normalized = normalize_spectrum(spectrum)
    smoothed = smooth_spectrum(normalized, sigma=sigma)
    return find_doa_peaks(
        smoothed,
        azimuth_grid_deg=azimuth_grid_deg,
        height=height,
        distance=distance,
        prominence=prominence,
    )
