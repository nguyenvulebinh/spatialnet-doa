"""Classical DOA estimation (pyroomacoustics NormMUSIC) for any microphone array.

Pass the array's `mics_m` as `mic_pos`. The defaults are the bundled 66 mm square.
"""
from .estimator import estimate_doa, select_doa_for_target

__all__ = ["estimate_doa", "select_doa_for_target"]
