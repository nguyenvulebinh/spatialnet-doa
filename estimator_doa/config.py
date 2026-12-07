"""NormMUSIC and peak-detection defaults.

`MIC_POS` and `DEFAULT_MIC_CHANNELS` are only defaults for direct library calls. `infer.py`
passes the geometry from `--geo` and the channels from `--mic-channels` instead. Angles are in
the geometry's frame: 0 degrees is +x, and theta = atan2(y, x).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

# Bundled 66 mm square (samples/geo/square_66mm.json), meters, array frame.
DEFAULT_MICS = [
    [0.033, -0.033, 0.0],
    [0.033, 0.033, 0.0],
    [-0.033, 0.033, 0.0],
    [-0.033, -0.033, 0.0],
]

# --- Geometry ---------------------------------------------------------------
MIC_POS = np.asarray(DEFAULT_MICS, dtype=np.float64)  # (n_mics, 3)
FS = 16000
SPEED_OF_SOUND = 343.0

# Raw microphones of a 6-channel XVF3800 USB capture (ch0 = device beam, ch1 = device ASR
# stream, ch2-5 = raw mics in MIC_POS order).
DEFAULT_MIC_CHANNELS: Tuple[int, ...] = (2, 3, 4, 5)

# --- STFT ---------------------------------------------------------------
N_FFT = 512
HOP = 160  # 10 ms @ 16 kHz
WINDOW = "hann"

# --- NormMUSIC ---------------------------------------------------------------
# num_src must be smaller than the number of microphones: MUSIC's noise subspace has
# dimension (n_mics - num_src).
NUM_SRC = 2
AZIMUTH_GRID_DEG = np.arange(360)
FREQ_RANGE_HZ: Tuple[float, float] = (300.0, 3400.0)  # speech band

# --- Peak detection ---------------------------------------------------------------
SMOOTH_SIGMA = 2.0
PEAK_HEIGHT = 0.25
PEAK_DISTANCE_DEG = 10
PEAK_PROMINENCE = 0.08

# --- Target selection ---------------------------------------------------------------
TARGET_MATCH_TOLERANCE_DEG = 15.0
