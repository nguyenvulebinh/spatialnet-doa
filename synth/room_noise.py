"""Background noise for one session, built from the step 1 noise banks.

Three parts:

1. Diffuse bed: mono ``diffuse`` clips, one per microphone, mixed so their cross-channel
   coherence matches a spherically isotropic field on this array (``synth.noise``).
2. Device floor: a recording with one channel per microphone, in ``mics_m`` order. It carries
   the array's own coherence, self-noise, and per-channel gain spread.
3. Point sources: mono ``point`` clips placed as extra room sources by ``synth.render``. This
   module only loads and loops them.

``make_room_noise`` normalizes the sum with one global scale, not per channel, so the device
floor's per-channel level differences survive into the mixture.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import istft, stft

from synth.noise import gen_desired_spatial_coherence
from synth.paths import NOISE_ROOT, from_relative

DEVICE_FLOOR_PATH = NOISE_ROOT / "device_floor.wav"
NOISE_INDEX_PATH = NOISE_ROOT / "noise_index.jsonl"
SILENCE_TARGET_PATH = NOISE_ROOT / "silence_target.wav"

SELF_NOISE_RATIO = 0.02  # small independent white floor per microphone


@lru_cache(maxsize=1)
def load_noise_index() -> Tuple[Dict, ...]:
    if not NOISE_INDEX_PATH.is_file():
        raise FileNotFoundError(f"{NOISE_INDEX_PATH} missing -- run scripts/1_prepare_noise.py first")
    with NOISE_INDEX_PATH.open(encoding="utf-8") as f:
        return tuple(json.loads(line) for line in f)


def clips_for(role: str, split: str) -> List[Dict]:
    """`role`: "diffuse" or "point". Clips are split like speech, so no clip is used in both
    training and evaluation."""
    rows = [r for r in load_noise_index() if r["role"] == role and r["split"] == split]
    if not rows:
        raise ValueError(f"no noise clips for role={role!r} split={split!r} -- check noise_index.jsonl")
    return rows


def pick_diffuse_clip_paths(rng: np.random.Generator, split: str, n: int) -> List[str]:
    """`n` clip paths, drawn with replacement, one per microphone of the diffuse bed."""
    rows = clips_for("diffuse", split)
    return [rows[i]["path"] for i in rng.integers(0, len(rows), size=n)]


def pick_point_clip(rng: np.random.Generator, split: str) -> Dict:
    rows = clips_for("point", split)
    return rows[int(rng.integers(0, len(rows)))]


def _read_full(path: Path) -> Tuple[np.ndarray, int]:
    x, fs = sf.read(str(path), dtype="float64", always_2d=True)
    return x, fs


@lru_cache(maxsize=64)
def _cached_mono(rel_or_abs_path: str) -> Tuple[np.ndarray, int]:
    path = Path(rel_or_abs_path)
    if not path.is_absolute():
        path = from_relative(rel_or_abs_path)
    x, fs = _read_full(path)
    return x[:, 0], fs


def _loop_to_length(x: np.ndarray, n: int, offset: int) -> np.ndarray:
    """Tile `x` (1D) to at least `offset + n` samples, then slice `[offset:offset+n]`."""
    if len(x) == 0:
        return np.zeros(n, dtype=np.float32)
    reps = int(np.ceil((offset + n) / len(x))) + 1
    tiled = np.tile(x, reps)
    return tiled[offset:offset + n].astype(np.float32)


def load_point_source_clip(clip_path: str, fs: int, n_samples: int, offset_s: float = 0.0) -> np.ndarray:
    """Mono clip looped or trimmed to exactly `n_samples` at `fs`."""
    x, clip_fs = _cached_mono(clip_path)
    if clip_fs != fs:
        from scipy.signal import resample_poly

        x = resample_poly(x, fs, clip_fs)
    offset = int(round(offset_s * fs)) % max(len(x), 1)
    return _loop_to_length(x, n_samples, offset)


def gen_diffuse_noise(
    mics_m: np.ndarray,
    fs: int,
    n_samples: int,
    rng: np.random.Generator,
    clip_paths: Sequence[str],
    offsets_s: Optional[Sequence[float]] = None,
    nfft: int = 256,
) -> np.ndarray:
    """`[M, n_samples]` diffuse field driven by real mono clips instead of white noise, so it
    keeps a real spectrum and real non-stationarity."""
    m = len(mics_m)
    _, cs = gen_desired_spatial_coherence(mics_m, fs)
    if offsets_s is None:
        offsets_s = [float(rng.uniform(0.0, 30.0)) for _ in range(m)]

    driving = np.zeros((m, n_samples + nfft), dtype=np.float64)
    for i in range(m):
        clip_path = clip_paths[i % len(clip_paths)]
        x, clip_fs = _cached_mono(clip_path)
        if clip_fs != fs:
            from scipy.signal import resample_poly

            x = resample_poly(x, fs, clip_fs)
        offset = int(round(offsets_s[i] * fs)) % max(len(x), 1)
        driving[i] = _loop_to_length(x, n_samples + nfft, offset)
    driving = driving - driving.mean(axis=-1, keepdims=True)
    driving = driving / (np.sqrt(np.mean(driving ** 2, axis=-1, keepdims=True)) + 1e-8)

    _, _, mat_n = stft(driving, window="hann", nperseg=nfft, noverlap=int(0.75 * nfft), nfft=nfft)
    mat_x = np.einsum("fmn,mft->nft", np.conj(cs), mat_n)
    _, x = istft(mat_x, window="hann", nperseg=nfft, noverlap=int(0.75 * nfft), nfft=nfft)
    x = x[:, :n_samples]
    if x.shape[1] < n_samples:
        x = np.pad(x, ((0, 0), (0, n_samples - x.shape[1])))
    return x.astype(np.float32)


def load_device_floor_segment(
    n_samples: int, fs: int, offset_s: float = 0.0, rotation: int = 0, mirror: bool = False
) -> np.ndarray:
    """`[C, n_samples]` slice of the device floor at `offset_s`, looped if needed.

    `rotation` rolls channels by that many positions (`0 .. C-1`). `mirror` reverses channel
    order. Both reuse one recording without repeating the same channel-to-position mapping.
    """
    x, floor_fs = _read_full(DEVICE_FLOOR_PATH)  # [T, C]
    if floor_fs != fs:
        from scipy.signal import resample_poly

        x = resample_poly(x, fs, floor_fs, axis=0)
    offset = int(round(offset_s * fs)) % max(len(x), 1)
    reps = int(np.ceil((offset + n_samples) / len(x))) + 1
    tiled = np.tile(x, (reps, 1))
    seg = tiled[offset:offset + n_samples]  # [n_samples, C]
    if mirror:
        seg = seg[:, ::-1]
    seg = np.roll(seg, rotation, axis=1)
    return seg.T.astype(np.float32)  # [C, n_samples]


def make_room_noise(
    mics_m: np.ndarray,
    fs: int,
    n_samples: int,
    rng: np.random.Generator,
    diffuse_clip_paths: Sequence[str],
    diffuse_offsets_s: Sequence[float],
    device_floor_offset_s: float,
    device_floor_rotation: int,
    device_floor_mirror: bool,
    self_noise_ratio: float = SELF_NOISE_RATIO,
    w_diffuse: float = 0.15,
    w_floor: float = 0.8,
) -> np.ndarray:
    """`[M, n_samples]` sum of diffuse bed, device floor, and white self-noise.

    `w_diffuse`, `w_floor`, and `self_noise_ratio` are power weights, renormalized to sum
    to 1. The device floor dominates the spectrum; the diffuse bed adds variety so sessions do
    not all reuse one loop.
    """
    m = len(mics_m)
    total = w_diffuse + w_floor + self_noise_ratio
    w_diffuse, w_floor, w_self = w_diffuse / total, w_floor / total, self_noise_ratio / total

    diffuse = gen_diffuse_noise(mics_m, fs, n_samples, rng, diffuse_clip_paths, diffuse_offsets_s)
    diffuse = diffuse / (np.sqrt(np.mean(diffuse ** 2)) + 1e-8)

    floor = load_device_floor_segment(n_samples, fs, device_floor_offset_s, device_floor_rotation, device_floor_mirror)
    if floor.shape[0] != m:
        raise ValueError(
            f"device floor has {floor.shape[0]} channels but the array has {m} microphones; "
            "the recording must have one channel per microphone, in the same order as mics_m"
        )
    floor = floor / (np.sqrt(np.mean(floor ** 2)) + 1e-8)

    self_noise = rng.standard_normal((m, n_samples)).astype(np.float32)
    self_noise = self_noise / (np.sqrt(np.mean(self_noise ** 2)) + 1e-8)

    mix = math.sqrt(w_diffuse) * diffuse + math.sqrt(w_floor) * floor + math.sqrt(w_self) * self_noise
    global_rms = float(np.sqrt(np.mean(mix ** 2)) + 1e-8)
    return (mix / global_rms).astype(np.float32)
