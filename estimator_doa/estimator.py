"""`estimate_doa(audio, fs)` returns dominant DOA candidates; `select_doa_for_target` picks
the one closest to a requested angle.

This module only chooses an angle. Enhancement is `spatialnet_doa.SpatialNetModel`, e.g.:

    from estimator_doa import estimate_doa, select_doa_for_target
    from spatialnet_doa import SpatialNetModel

    candidates = estimate_doa(audio, fs=44100, mic_channels=[2, 3, 4, 5], mic_pos=mics_m)
    theta = select_doa_for_target(candidates, target_deg=40.0)
    if theta is not None:
        enhanced = model(mixture=mixture_16k, theta_deg=torch.tensor([theta]))
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .config import (
    AZIMUTH_GRID_DEG,
    DEFAULT_MIC_CHANNELS,
    FREQ_RANGE_HZ,
    FS,
    HOP,
    MIC_POS,
    N_FFT,
    NUM_SRC,
    PEAK_DISTANCE_DEG,
    PEAK_HEIGHT,
    PEAK_PROMINENCE,
    SMOOTH_SIGMA,
    SPEED_OF_SOUND,
    TARGET_MATCH_TOLERANCE_DEG,
    WINDOW,
)
from .norm_music import build_norm_music, run_norm_music
from .peak_detection import build_candidates
from .stft import compute_stft

__all__ = [
    "estimate_doa",
    "select_doa_for_target",
    "compute_spectrum",
    "circular_distance_deg",
]


def _resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Resample `(C, T)` audio from `sr_in` to `sr_out`."""
    if sr_in == sr_out:
        return audio
    try:
        import torch
        import torchaudio.functional as AF

        x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        return AF.resample(x, sr_in, sr_out).numpy()
    except ImportError:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(sr_in, sr_out)
        return resample_poly(audio, sr_out // g, sr_in // g, axis=-1)


def _select_mic_channels(
    audio: np.ndarray,
    mic_channels: Optional[Sequence[int]],
    n_mics: int,
) -> Sequence[int]:
    n_channels = audio.shape[0]
    if mic_channels is not None:
        if len(mic_channels) != n_mics:
            raise ValueError(
                f"mic_channels must select exactly {n_mics} channels to match mic_pos, "
                f"got {len(mic_channels)}"
            )
        return mic_channels
    if n_channels == n_mics:
        return tuple(range(n_channels))
    if n_channels > max(DEFAULT_MIC_CHANNELS):
        return DEFAULT_MIC_CHANNELS[:n_mics]
    raise ValueError(
        f"cannot auto-select {n_mics} mic channels from audio with {n_channels} channels; "
        f"pass mic_channels explicitly"
    )


def compute_spectrum(
    audio: np.ndarray,
    fs: int,
    mic_channels: Optional[Sequence[int]] = None,
    mic_pos: np.ndarray = MIC_POS,
    num_src: int = NUM_SRC,
    azimuth_grid_deg: np.ndarray = AZIMUTH_GRID_DEG,
    freq_range: Sequence[float] = FREQ_RANGE_HZ,
    n_fft: int = N_FFT,
    hop: int = HOP,
    window: str = WINDOW,
    c: float = SPEED_OF_SOUND,
) -> np.ndarray:
    """Channel-select, resample, STFT, and NormMUSIC: the raw `(360,)` spectrum.

    Separate from `estimate_doa` so callers can plot the spectrum themselves.
    """
    audio = np.asarray(audio)
    if audio.ndim != 2:
        raise ValueError(f"expected audio.shape == (C, T), got {audio.shape}")

    channels = _select_mic_channels(audio, mic_channels, len(mic_pos))
    mic_audio = audio[list(channels), :]

    if fs != FS:
        mic_audio = _resample(mic_audio, fs, FS)

    X = compute_stft(mic_audio, fs=FS, n_fft=n_fft, hop=hop, window=window)
    doa = build_norm_music(
        mic_pos=mic_pos, fs=FS, n_fft=n_fft, c=c, num_src=num_src, azimuth_deg=azimuth_grid_deg
    )
    return run_norm_music(X, doa=doa, freq_range=freq_range)


def estimate_doa(
    audio: np.ndarray,
    fs: int,
    mic_channels: Optional[Sequence[int]] = None,
    mic_pos: np.ndarray = MIC_POS,
    num_src: int = NUM_SRC,
    azimuth_grid_deg: np.ndarray = AZIMUTH_GRID_DEG,
    freq_range: Sequence[float] = FREQ_RANGE_HZ,
    n_fft: int = N_FFT,
    hop: int = HOP,
    window: str = WINDOW,
    c: float = SPEED_OF_SOUND,
    sigma: float = SMOOTH_SIGMA,
    height: float = PEAK_HEIGHT,
    distance: float = PEAK_DISTANCE_DEG,
    prominence: float = PEAK_PROMINENCE,
) -> List[Dict[str, float]]:
    """Estimate dominant DOAs from a multichannel recording.

    Args:
        audio: `(C, T)` waveform. If `C` matches `len(mic_pos)` it is used as-is. Otherwise pass
            `mic_channels` in `mic_pos` row order; without it, `DEFAULT_MIC_CHANNELS` (the
            XVF3800 layout) is tried.
        fs: sample rate of `audio` in Hz, resampled internally to `config.FS` if different.

    Returns:
        Candidates sorted descending by score, e.g.
        `[{"theta": 44.2, "score": 0.91}, {"theta": 133.8, "score": 0.87}]`.
    """
    spectrum = compute_spectrum(
        audio,
        fs,
        mic_channels=mic_channels,
        mic_pos=mic_pos,
        num_src=num_src,
        azimuth_grid_deg=azimuth_grid_deg,
        freq_range=freq_range,
        n_fft=n_fft,
        hop=hop,
        window=window,
        c=c,
    )
    return build_candidates(
        spectrum,
        azimuth_grid_deg=azimuth_grid_deg,
        sigma=sigma,
        height=height,
        distance=distance,
        prominence=prominence,
    )


def circular_distance_deg(a: float, b: float) -> float:
    """Shortest angular distance between two azimuths in degrees, e.g. 355 vs 5 -> 10 (not 350)."""
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def select_doa_for_target(
    candidates: List[Dict[str, float]],
    target_deg: float,
    tolerance_deg: float = TARGET_MATCH_TOLERANCE_DEG,
) -> Optional[float]:
    """Pick the candidate closest to `target_deg`, or `None` if none are close enough."""
    if not candidates:
        return None
    best = min(candidates, key=lambda cand: circular_distance_deg(cand["theta"], target_deg))
    if circular_distance_deg(best["theta"], target_deg) > tolerance_deg:
        return None
    return best["theta"]
