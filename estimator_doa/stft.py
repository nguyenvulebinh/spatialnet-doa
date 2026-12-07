"""Multichannel STFT for NormMUSIC.

`scipy.signal.stft` on a `(C, T)` array with `axis=-1` directly returns `(C, F, Frames)` --
exactly the shape `pyroomacoustics.doa.NormMUSIC.locate_sources` expects, so no manual
transpose is needed.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import stft

from .config import FS, HOP, N_FFT, WINDOW


def compute_stft(
    audio: np.ndarray,
    fs: int = FS,
    n_fft: int = N_FFT,
    hop: int = HOP,
    window: str = WINDOW,
) -> np.ndarray:
    """Compute the multichannel STFT of `audio`.

    Args:
        audio: `(C, T)` real-valued waveform.
        fs: sample rate in Hz.
        n_fft: FFT size.
        hop: hop size in samples.
        window: scipy window name.

    Returns:
        Complex `(C, F, Frames)` array, `F = n_fft // 2 + 1`.
    """
    if audio.ndim != 2:
        raise ValueError(f"expected audio.shape == (C, T), got {audio.shape}")

    _freqs, _times, X = stft(
        audio,
        fs=fs,
        window=window,
        nperseg=n_fft,
        noverlap=n_fft - hop,
        nfft=n_fft,
        axis=-1,
        boundary=None,
        padded=False,
    )
    return X
