"""Step 3: render one planned session.

``render_session(row)`` reads each speaker's mono wav, places it on the timeline, simulates
the room on the planned array, adds noise, and returns the M-channel mixture plus each
speaker's direct-path stem at mic 0. The only randomness is ``row.noise_seed``; every other
choice was made in step 2 and is stored on ``row``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyroomacoustics as pra
import soundfile as sf
from scipy.signal import resample_poly

from synth.noise import calibrate_noise_to_snr
from synth.noise import measured_snr_db as _measured_snr_db
from synth.noise import rms
from synth.paths import FS
from synth.planner import SessionPlanRow
from synth.room_noise import load_point_source_clip, make_room_noise
from synth.rt60 import rt60_to_octave_band_material

ANECHOIC_ABSORPTION = 0.99  # near fully absorbing walls, for direct-path-only renders

# Hybrid simulation: a low image-source order for early reflections, ray tracing for the tail.
RAY_TRACING_N_RAYS = 5000
RAY_TRACING_RECEIVER_RADIUS_M = 0.05
ISM_MAX_ORDER_WITH_RAY_TRACING = 10


def rotate_xy(x: float, y: float, yaw_rad: float) -> Tuple[float, float]:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return c * x - s * y, s * x + c * y


def member_xyz(mic_center: List[float], yaw_rad: float, theta_deg: float, r_m: float, z_m: float) -> List[float]:
    """Room position of a source at `theta_deg` in the array frame (0 deg is +x, 90 deg is +y).

    `yaw_rad` only turns the array inside the room. It never changes the angle label, which is
    why `mics_m` is also stored in the array frame.
    """
    th = math.radians(theta_deg)
    dx, dy = r_m * math.cos(th), r_m * math.sin(th)
    dx, dy = rotate_xy(dx, dy, yaw_rad)
    return [mic_center[0] + dx, mic_center[1] + dy, z_m]


def mic_array_xyz(mic_center: List[float], yaw_rad: float, mics_local: List[List[float]]) -> np.ndarray:
    abs_mics = []
    for lx, ly, lz in mics_local:
        dx, dy = rotate_xy(lx, ly, yaw_rad)
        abs_mics.append([mic_center[0] + dx, mic_center[1] + dy, mic_center[2] + lz])
    return np.asarray(abs_mics, dtype=float)


def table_image_xyz(xyz: List[float], mic_center_z: float, table_z_offset_m: float, room_h: float) -> List[float]:
    """Mirror `xyz` about a tabletop `table_z_offset_m` below the array.

    The shoebox only models floor and ceiling, so the table reflection is added as its own
    image source.
    """
    table_z_abs = mic_center_z - table_z_offset_m
    image_z = 2.0 * table_z_abs - xyz[2]
    image_z = float(np.clip(image_z, 0.05, room_h - 0.05))
    return [xyz[0], xyz[1], image_z]


def _dbfs_to_lin(dbfs: float) -> float:
    return 10.0 ** (dbfs / 20.0)


def _load_mono(path: str, fs: int) -> np.ndarray:
    audio, sr = sf.read(path, always_2d=False, dtype="float32")
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype(np.float32)
    if sr != fs:
        t_old = np.linspace(0, 1, num=len(audio), endpoint=False)
        n_new = int(round(len(audio) * fs / sr))
        t_new = np.linspace(0, 1, num=max(n_new, 1), endpoint=False)
        audio = np.interp(t_new, t_old, audio).astype(np.float32)
    return audio


def _resample_roundtrip(x: np.ndarray, fs: int) -> np.ndarray:
    """16 kHz -> 44.1 kHz -> 16 kHz, adding the filter fingerprint of a resampling chain."""
    up = resample_poly(x, 441, 160)  # 16000 * 441 / 160 = 44100
    down = resample_poly(up, 160, 441)
    return _fit_length(down.astype(np.float32), len(x))


def _rms_normalize(x: np.ndarray, target_dbfs: float) -> np.ndarray:
    cur = rms(x)
    if cur < 1e-9:
        return x
    return (x * (_dbfs_to_lin(target_dbfs) / cur)).astype(np.float32)


def _fit_length(x: np.ndarray, n: int) -> np.ndarray:
    if x.ndim == 1:
        if len(x) < n:
            return np.pad(x, (0, n - len(x))).astype(np.float32)
        return x[:n].astype(np.float32)
    if x.shape[-1] < n:
        pad = [(0, 0)] * (x.ndim - 1) + [(0, n - x.shape[-1])]
        return np.pad(x, pad).astype(np.float32)
    return x[..., :n].astype(np.float32)


def _build_dry_tracks(row: SessionPlanRow, fs: int) -> Tuple[Dict[int, np.ndarray], int]:
    """Load each speaker, normalize to `row.source_level_dbfs`, and place it at `start_s`.

    The session length comes from the real wav lengths, not the planned `dur_s`, so audio is
    never cut short.
    """
    def _load_and_prep(sig_path: str) -> np.ndarray:
        sig = _load_mono(sig_path, fs)
        if row.resample_roundtrip:
            sig = _resample_roundtrip(sig, fs)
        return _rms_normalize(sig, row.source_level_dbfs)

    raw = {m.idx: _load_and_prep(m.source_audio) for m in row.members}
    session_duration_s = max(m.start_s + len(raw[m.idx]) / fs for m in row.members)
    n = int(round(session_duration_s * fs))

    tracks: Dict[int, np.ndarray] = {}
    for m in row.members:
        sig = raw[m.idx]
        buf = np.zeros(n, dtype=np.float32)
        a = int(round(m.start_s * fs))
        b = min(n, a + len(sig))
        if b > a:
            buf[a:b] = sig[: b - a]
        tracks[m.idx] = buf
    return tracks, n


def _render_dp_mic0(sig: np.ndarray, source_xyz: List[float], mics_abs: np.ndarray, room_dim: List[float], fs: int) -> np.ndarray:
    """One source's direct path at mic 0 (`max_order=0`, its own anechoic room)."""
    room = pra.ShoeBox(room_dim, fs=fs, materials=pra.Material(ANECHOIC_ABSORPTION), max_order=0)
    room.add_microphone_array(mics_abs.T)
    room.add_source(source_xyz, signal=sig)
    room.simulate()
    return np.asarray(room.mic_array.signals[0], dtype=np.float32)


def _build_room_sim(row: SessionPlanRow, fs: int) -> Tuple[pra.ShoeBox, float, int]:
    """Reverberant room with 7-band absorption, air absorption, and hybrid simulation."""
    material_spec, sabine_max_order = rt60_to_octave_band_material(row.rt60_s, row.room)
    use_rt = row.use_ray_tracing
    max_order = min(sabine_max_order, ISM_MAX_ORDER_WITH_RAY_TRACING) if use_rt else sabine_max_order
    room = pra.ShoeBox(
        row.room,
        fs=fs,
        materials=pra.Material(material_spec),
        max_order=max_order,
        air_absorption=True,
        ray_tracing=use_rt,
    )
    if use_rt:
        room.set_ray_tracing(n_rays=RAY_TRACING_N_RAYS, receiver_radius=RAY_TRACING_RECEIVER_RADIUS_M)
    return room, material_spec["coeffs"][3], max_order  # 1 kHz band coefficient reported as `absorption`


def _apply_channel_filter(x: np.ndarray, gain_db: float, delay_samples: float, tilt: float) -> np.ndarray:
    """One channel's gain, fractional delay, and first-order tilt relative to mic 0."""
    if abs(gain_db) < 1e-9 and abs(delay_samples) < 1e-9 and abs(tilt) < 1e-9:
        return x.astype(np.float32)
    y = np.asarray(x, dtype=np.float64)
    if abs(tilt) > 1e-9:
        y = y + tilt * np.diff(y, prepend=y[:1])
    if abs(delay_samples) > 1e-9:
        n = len(y)
        Y = np.fft.rfft(y, n)
        freqs = np.fft.rfftfreq(n)
        Y = Y * np.exp(-2j * np.pi * freqs * delay_samples)
        y = np.fft.irfft(Y, n)
    if abs(gain_db) > 1e-9:
        y = y * (10.0 ** (gain_db / 20.0))
    return y.astype(np.float32)


def _apply_common_tilt(x: np.ndarray, tilt: float) -> np.ndarray:
    """The same first-order high-frequency tilt on every channel of `x` (`[T]` or `[M, T]`)."""
    y = np.asarray(x, dtype=np.float64)
    d = np.diff(y, axis=-1, prepend=y[..., :1])
    return (y + tilt * d).astype(np.float32)


def apply_mic_imperfections(
    mixture: np.ndarray, gains_db: Sequence[float], delays_samples: Sequence[float], tilts: Sequence[float]
) -> np.ndarray:
    """`mixture`: [M, T]. Mic 0 is the reference and is left untouched; every other channel
    gets its planned mismatch."""
    out = mixture.astype(np.float32).copy()
    for i in range(1, mixture.shape[0]):
        out[i] = _apply_channel_filter(mixture[i], gains_db[i], delays_samples[i], tilts[i])
    return out


@dataclass
class RenderResult:
    mixture: np.ndarray  # [n_mics, n_samples]
    dp_stems: Dict[int, np.ndarray]  # member idx -> [n_samples], mic 0 only
    session_duration_s: float
    n_samples: int
    absorption: float
    max_order: int
    mics_abs: np.ndarray  # [n_mics, 3]
    members_xyz: Dict[int, List[float]]
    measured_snr_db: float
    measured_sir_db: Optional[float]
    loudest_member_idx: int


def render_session(row: SessionPlanRow, fs: int = FS) -> RenderResult:
    yaw_rad = math.radians(row.array_yaw_deg)
    mics_abs = mic_array_xyz(row.mic_center, yaw_rad, row.mics_m)
    members_xyz = {m.idx: member_xyz(row.mic_center, yaw_rad, m.theta_deg, m.r_m, m.z_m) for m in row.members}

    dry_tracks, n = _build_dry_tracks(row, fs)
    session_duration_s = n / fs

    measured_sir_db: Optional[float] = None
    if row.sir_db is not None and row.target_member_idx is not None:
        # Test grid only: scale each interferer so the SIR received at mic 0 (which includes
        # distance) matches `row.sir_db`.
        base_dp = {
            m.idx: _render_dp_mic0(dry_tracks[m.idx], members_xyz[m.idx], mics_abs, row.room, fs)
            for m in row.members
        }
        target_rms = rms(base_dp[row.target_member_idx])
        for m in row.members:
            if m.idx == row.target_member_idx:
                continue
            desired_rms = target_rms / (10.0 ** (row.sir_db / 20.0))
            cur_rms = rms(base_dp[m.idx])
            if cur_rms > 1e-9:
                dry_tracks[m.idx] = (dry_tracks[m.idx] * (desired_rms / cur_rms)).astype(np.float32)

    # Direct-path stems are the training targets and the SNR reference. They get the same
    # shared tilt as the mixture, so the model is not asked to undo the array's own response.
    dp_stems = {
        m.idx: _apply_common_tilt(
            _fit_length(_render_dp_mic0(dry_tracks[m.idx], members_xyz[m.idx], mics_abs, row.room, fs), n),
            tilt=row.common_tilt,
        )
        for m in row.members
    }

    loudest_idx = max(dp_stems, key=lambda k: rms(dp_stems[k]))

    room_sim, absorption, max_order = _build_room_sim(row, fs)
    room_sim.add_microphone_array(mics_abs.T)
    for m in row.members:
        room_sim.add_source(members_xyz[m.idx], signal=dry_tracks[m.idx])

    # Table reflection: one attenuated image per speaker, in the mixture only. The target
    # stays the clean direct path.
    if row.table_gain > 1e-6:
        for m in row.members:
            image_xyz = table_image_xyz(members_xyz[m.idx], row.mic_center[2], row.table_z_offset_m, row.room[2])
            room_sim.add_source(image_xyz, signal=(dry_tracks[m.idx] * row.table_gain).astype(np.float32))

    # Directional noise: each clip's direct path at mic 0 is set `level_db` relative to the
    # loudest speaker.
    for pn in row.point_noises:
        xyz = member_xyz(row.mic_center, yaw_rad, pn["theta_deg"], pn["r_m"], pn["z_m"])
        clip_sig = load_point_source_clip(pn["clip_path"], fs, n, offset_s=pn["offset_s"])
        probe_rms = rms(_render_dp_mic0(clip_sig, xyz, mics_abs, row.room, fs))
        desired_rms = rms(dp_stems[loudest_idx]) * (10.0 ** (pn["level_db"] / 20.0))
        if probe_rms > 1e-9:
            clip_sig = (clip_sig * (desired_rms / probe_rms)).astype(np.float32)
        room_sim.add_source(xyz, signal=clip_sig)

    room_sim.simulate()
    mixture = _fit_length(np.asarray(room_sim.mic_array.signals, dtype=np.float32), n)
    # The shared tilt applies to the simulated room before the device-floor bed is added;
    # that bed already carries the recording's own spectrum.
    mixture = _apply_common_tilt(mixture, tilt=row.common_tilt)

    # Diffuse bed + device floor + self-noise, scaled to `row.snr_db` against the loudest
    # speaker's direct path at mic 0.
    rng = np.random.default_rng(row.noise_seed)
    unit_noise = make_room_noise(
        mics_abs,
        fs,
        n,
        rng,
        diffuse_clip_paths=row.diffuse_clip_paths,
        diffuse_offsets_s=row.diffuse_offsets_s,
        device_floor_offset_s=row.device_floor_offset_s,
        device_floor_rotation=row.device_floor_rotation,
        device_floor_mirror=row.device_floor_mirror,
    )
    noise = calibrate_noise_to_snr(unit_noise, dp_stems[loudest_idx], row.snr_db)
    mixture = mixture + noise
    measured_snr = _measured_snr_db(dp_stems[loudest_idx], noise[0])

    # A hardware mismatch affects everything a channel picks up, so it is applied last.
    if row.mic_gain_db:
        mixture = apply_mic_imperfections(mixture, row.mic_gain_db, row.mic_delay_samples, row.mic_tilt)

    peak = float(np.max(np.abs(mixture)) + 1e-8)
    if peak > 0.99:
        mixture = mixture * (0.99 / peak)

    if row.sir_db is not None and row.target_member_idx is not None:
        target_rms = rms(dp_stems[row.target_member_idx])
        interferer_rmses = [rms(dp_stems[m.idx]) for m in row.members if m.idx != row.target_member_idx]
        loudest_interferer_rms = max(interferer_rmses) if interferer_rmses else None
        measured_sir_db = (
            20.0 * math.log10((target_rms + 1e-12) / (loudest_interferer_rms + 1e-12))
            if loudest_interferer_rms is not None
            else None
        )

    return RenderResult(
        mixture=mixture,
        dp_stems=dp_stems,
        session_duration_s=session_duration_s,
        n_samples=n,
        absorption=absorption,
        max_order=max_order,
        mics_abs=mics_abs,
        members_xyz=members_xyz,
        measured_snr_db=measured_snr,
        measured_sir_db=measured_sir_db,
        loudest_member_idx=loudest_idx,
    )
