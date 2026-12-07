"""Spatial coherence of a diffuse field, and SNR helpers.

``gen_desired_spatial_coherence`` follows the ANF-Generator method (Habets et al.,
"Generating Nonstationary Multisensor Signals under a Spatial Coherence Constraint"), as
used in NBSS (https://github.com/Audio-WestlakeU/NBSS). It returns per-frequency mixing
matrices that give independent driving signals the coherence of a spherically isotropic
field on the given microphone positions.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def gen_desired_spatial_coherence(
    mics_m: np.ndarray,
    fs: int,
    noise_field: str = "spherical",
    c: float = 343.0,
    nfft: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(DSC, Cs)`: desired spatial coherence and per-frequency mixing matrices.

    `mics_m`: shape (M, 3). `Cs`: shape (num_freqs, M, M).
    """
    mics_m = np.asarray(mics_m, dtype=float)
    assert mics_m.shape[1] == 3, mics_m.shape
    m = mics_m.shape[0]
    num_freqs = nfft // 2 + 1

    ww = 2 * np.pi * fs * np.arange(num_freqs) / nfft
    dist = np.linalg.norm(mics_m[:, None, :] - mics_m[None, :, :], axis=-1, keepdims=True)
    if noise_field == "spherical":
        dsc = np.sinc(ww * dist / (c * np.pi))
    else:
        raise ValueError(f"unsupported noise_field: {noise_field!r}")

    cs = np.zeros((num_freqs, m, m), dtype=np.complex128)
    for k in range(1, num_freqs):
        eigval, eigvec = np.linalg.eig(dsc[:, :, k])
        cs[k, ...] = eigvec.T * np.sqrt(np.maximum(eigval, 0.0))[:, None]
    return dsc, cs


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-12)


def calibrate_noise_to_snr(
    noise_unit_rms: np.ndarray,
    reference_signal: np.ndarray,
    snr_db: float,
) -> np.ndarray:
    """Scale unit-RMS `noise_unit_rms` so `20*log10(ref_rms/noise_rms) == snr_db`."""
    ref_rms = rms(reference_signal)
    target_noise_rms = ref_rms / (10.0 ** (snr_db / 20.0))
    return (noise_unit_rms * target_noise_rms).astype(np.float32)


def measured_snr_db(signal: np.ndarray, noise: np.ndarray) -> float:
    sig_rms = rms(signal)
    noise_rms = rms(noise)
    return float(20.0 * np.log10((sig_rms + 1e-12) / (noise_rms + 1e-12)))
