"""NormMUSIC spatial spectrum estimation via pyroomacoustics."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pyroomacoustics as pra

from .config import (
    AZIMUTH_GRID_DEG,
    FREQ_RANGE_HZ,
    FS,
    MIC_POS,
    N_FFT,
    NUM_SRC,
    SPEED_OF_SOUND,
)


def build_norm_music(
    mic_pos: np.ndarray = MIC_POS,
    fs: int = FS,
    n_fft: int = N_FFT,
    c: float = SPEED_OF_SOUND,
    num_src: int = NUM_SRC,
    azimuth_deg: np.ndarray = AZIMUTH_GRID_DEG,
) -> "pra.doa.NormMUSIC":
    """Construct a `pra.doa.NormMUSIC` localizer over a 1-degree azimuth grid.

    `num_src` must be smaller than `len(mic_pos)`: MUSIC's noise subspace has dimension
    `(n_mics - num_src)`, and an empty noise subspace gives a meaningless spectrum.
    """
    n_mics = len(mic_pos)
    if num_src >= n_mics:
        raise ValueError(
            f"num_src ({num_src}) must be < number of mics ({n_mics}); MUSIC's noise subspace "
            f"would otherwise be zero-dimensional and the spectrum degenerate"
        )
    return pra.doa.NormMUSIC(
        L=np.asarray(mic_pos, dtype=np.float64).T,
        fs=fs,
        nfft=n_fft,
        c=c,
        num_src=num_src,
        azimuth=np.deg2rad(azimuth_deg),
    )


def run_norm_music(
    X: np.ndarray,
    doa: Optional["pra.doa.NormMUSIC"] = None,
    freq_range: Sequence[float] = FREQ_RANGE_HZ,
    **build_kwargs,
) -> np.ndarray:
    """Run NormMUSIC localization on a multichannel STFT.

    Args:
        X: complex `(C, F, Frames)` STFT, as returned by `stft.compute_stft`.
        doa: a pre-built `NormMUSIC` instance to reuse; if `None`, one is built via
            `build_norm_music(**build_kwargs)`.
        freq_range: `(low_hz, high_hz)` frequency band used for localization.

    Returns:
        `(360,)` raw (unnormalized) spatial spectrum, one value per degree in `AZIMUTH_GRID_DEG`.
    """
    if doa is None:
        doa = build_norm_music(**build_kwargs)
    doa.locate_sources(X, freq_range=list(freq_range))
    return np.asarray(doa.grid.values, dtype=np.float64).copy()
