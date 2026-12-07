"""Step 1 helpers: screen the device-floor recording and the mono noise clips.

``scripts/1_prepare_noise.py`` writes ``data-bin/doa_synthetic/noise/``. Rendering reads that
output, not the original recordings.
"""
from __future__ import annotations

import hashlib
from typing import Sequence, Tuple

import numpy as np
from scipy.signal import welch

# Bands used only to record long-term spectral shape in ltas.json.
DEFAULT_BANDS_HZ: Sequence[Tuple[float, float]] = (
    (50, 100),
    (100, 200),
    (200, 500),
    (500, 1000),
    (1000, 2000),
    (2000, 4000),
    (4000, 8000),
)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-12)


def spectral_flatness(x: np.ndarray, fs: int, nperseg: int = 512, fmin_hz: float = 50.0) -> float:
    """Geometric over arithmetic mean of the PSD above `fmin_hz`.

    Near 1 for noise-like clips (used for the diffuse bed), near 0 for tonal clips (used as
    directional distractors). The role comes from this measurement, not the filename.
    """
    f, P = welch(np.asarray(x, dtype=np.float64), fs=fs, nperseg=min(nperseg, len(x)))
    P = P[f > fmin_hz] + 1e-20
    return float(np.exp(np.mean(np.log(P))) / np.mean(P))


def loudness_normalize(x: np.ndarray, target_dbfs: float) -> np.ndarray:
    cur = rms(x)
    if cur < 1e-9:
        return np.asarray(x, dtype=np.float32)
    gain = (10.0 ** (target_dbfs / 20.0)) / cur
    return (np.asarray(x, dtype=np.float64) * gain).astype(np.float32)


def declick_limiter(
    X: np.ndarray, fs: int, block_s: float = 1.0, ceiling_db_over_median: float = 10.0
) -> np.ndarray:
    """Attenuate loud transients (footsteps, knocks, coughs) in a stationary recording.

    Every channel gets the same gain per block, computed from the cross-channel mean, so the
    inter-mic coherence of the recording is kept. The gain is interpolated per sample so the
    limiter adds no clicks of its own.
    """
    x64 = np.asarray(X, dtype=np.float64)
    mono = x64.mean(axis=1) if x64.ndim > 1 else x64
    fl = max(1, int(block_s * fs))
    n_blocks = len(mono) // fl
    if n_blocks < 3:
        return X.astype(np.float32)

    block_rms_db = np.array(
        [20.0 * np.log10(np.sqrt(np.mean(mono[i * fl:(i + 1) * fl] ** 2)) + 1e-12) for i in range(n_blocks)]
    )
    ceiling_db = float(np.median(block_rms_db)) + ceiling_db_over_median
    gain_db = np.minimum(0.0, ceiling_db - block_rms_db)  # only ever attenuate

    centers = (np.arange(n_blocks) + 0.5) * fl
    sample_idx = np.arange(len(mono))
    gain_db_curve = np.interp(sample_idx, centers, gain_db, left=gain_db[0], right=gain_db[-1])
    gain_lin = 10.0 ** (gain_db_curve / 20.0)

    if x64.ndim > 1:
        gain_lin = gain_lin[:, None]
    return (x64 * gain_lin).astype(np.float32)


def assign_split(key: str, weights: Tuple[float, float, float] = (0.8, 0.1, 0.1)) -> str:
    """Stable train/dev/test assignment from a hash of `key`, so re-running step 1 never
    moves a clip to another split."""
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16)
    frac = (h % 1_000_003) / 1_000_003.0
    cum0, cum1 = weights[0], weights[0] + weights[1]
    if frac < cum0:
        return "train"
    if frac < cum1:
        return "dev"
    return "test"


def band_shape_db(x: np.ndarray, fs: int, bands: Sequence[Tuple[float, float]], ref_band: Tuple[float, float] = (500.0, 1000.0)) -> dict:
    f, P = welch(np.asarray(x, dtype=np.float64), fs=fs, nperseg=min(2048, len(x)))
    ref = P[(f >= ref_band[0]) & (f < ref_band[1])].mean() + 1e-20
    return {f"{lo:g}-{hi:g}": float(10.0 * np.log10(P[(f >= lo) & (f < hi)].mean() / ref + 1e-20)) for lo, hi in bands}
