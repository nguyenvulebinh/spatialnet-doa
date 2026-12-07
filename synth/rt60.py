"""RT60 -> (absorption, max_order) for a shoebox room.

Thin wrapper around `pyroomacoustics.inverse_sabine`, with a manual Sabine formula as a
fallback for the rare room/RT60 combinations it rejects (very short RT60 in a very large
room, where the required energy absorption coefficement would exceed 1.0).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import pyroomacoustics as pra

# Upper bound on the image-source order for unusual (room, RT60) combinations.
MAX_ORDER_CAP = 200


def _manual_sabine_absorption(rt60_s: float, room_dim: List[float]) -> float:
    l, w, h = room_dim
    volume = l * w * h
    surface = 2.0 * (l * w + l * h + w * h)
    absorption = 0.161 * volume / (surface * max(rt60_s, 1e-3))
    return float(np.clip(absorption, 1e-3, 1.0))


def rt60_to_absorption_and_order(rt60_s: float, room_dim: List[float]) -> Tuple[float, int]:
    """Return `(absorption, max_order)` for `pyroomacoustics.ShoeBox`."""
    try:
        absorption, max_order = pra.inverse_sabine(rt60_s, room_dim)
        absorption = float(np.clip(absorption, 1e-3, 1.0))
        max_order = int(max_order)
    except ValueError:
        # Room too large for the requested RT60 under inverse_sabine's own check;
        # fall back to a plain Sabine estimate and a conservative image-source order.
        absorption = _manual_sabine_absorption(rt60_s, room_dim)
        speed_of_sound = 343.0
        min_dim = min(room_dim[:2])
        max_order = int(math.ceil(speed_of_sound * rt60_s / max(min_dim, 1e-3)))
    return absorption, min(max_order, MAX_ORDER_CAP)


# `pyroomacoustics.acoustics.OctaveBandsFactory`'s default centers -- matching them exactly
# means `pra.Material({"coeffs": ..., "center_freqs": ...})` needs no resampling internally.
OCTAVE_BAND_CENTERS_HZ: List[float] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0]

# Absorption multiplier per octave band, relative to the broadband Sabine value. Furnished
# meeting rooms absorb more at high frequency than at low frequency.
BAND_ABSORPTION_TILT: List[float] = [0.55, 0.7, 0.85, 1.0, 1.35, 1.8, 2.3]


def rt60_to_octave_band_material(rt60_s: float, room_dim: List[float]) -> Tuple[Dict, int]:
    """Return `(material_dict, max_order)`, where `material_dict` is ready to pass straight
    into `pra.Material(...)` as a 7-band (125 Hz-8 kHz) frequency-dependent absorber, built by
    tilting the broadband Sabine-inverted coefficient per `BAND_ABSORPTION_TILT`."""
    absorption, max_order = rt60_to_absorption_and_order(rt60_s, room_dim)
    coeffs = [float(np.clip(absorption * t, 1e-3, 0.99)) for t in BAND_ABSORPTION_TILT]
    return {"coeffs": coeffs, "center_freqs": OCTAVE_BAND_CENTERS_HZ}, max_order
