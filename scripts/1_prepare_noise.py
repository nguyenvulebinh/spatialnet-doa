#!/usr/bin/env python
"""Step 1: screen the noise inputs into the banks used by steps 2 and 3.

Inputs (default: the bundled ``samples/noise``):
  - ``--device-floor``: a quiet-room recording from the array, one channel per microphone
    after ``--channels`` selects them, in the same order as the geometry's ``mics_m``
  - ``--clips-dir``: mono non-speech clips. A clip under ``train/``, ``dev/``, or ``test/``
    keeps that split; others are hash-assigned

Writes ``data-bin/doa_synthetic/noise/``:
  - ``device_floor.wav``             selected channels, 16 kHz, transients attenuated
  - ``mono/{split}/<clip_id>.wav``   screened, loudness-normalized clips
  - ``silence_target.wav``           zeros, the target of null-direction rows
  - ``noise_index.jsonl``            one row per clip: split, role (diffuse or point), ...
  - ``ltas.json``                    long-term band shapes, for reference

Usage:
    python scripts/1_prepare_noise.py
    python scripts/1_prepare_noise.py --device-floor room.wav --channels 2,3,4,5 --clips-dir clips/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm

from synth.noise_bank import (
    DEFAULT_BANDS_HZ,
    assign_split,
    band_shape_db,
    declick_limiter,
    loudness_normalize,
    spectral_flatness,
)
from synth.paths import FS, NOISE_ROOT, SAMPLE_DEVICE_FLOOR, SAMPLE_NOISE_DIR, ensure_output_dirs, to_relative
MIN_CLIP_RMS_DBFS = -45.0
MIN_CLIP_DUR_S = 0.5
CLIP_TARGET_DBFS = -20.0
FLATNESS_ROLE_THRESHOLD = 0.06  # at or above: diffuse bed; below: directional distractor
SILENCE_TARGET_DUR_S = 120.0  # longer than any session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device-floor", type=Path, default=SAMPLE_DEVICE_FLOOR, help="multichannel quiet-room recording")
    parser.add_argument("--clips-dir", type=Path, default=SAMPLE_NOISE_DIR, help="directory of mono non-speech clips")
    parser.add_argument("--out-dir", type=Path, default=NOISE_ROOT)
    parser.add_argument(
        "--channels",
        type=str,
        default="0,1,2,3",
        help="comma-separated channels of --device-floor to keep. "
        "The result must have one channel per microphone in the geometry. "
        "Example: an XVF3800 file uses 2,3,4,5 to keep its four raw mics",
    )
    return parser.parse_args()


def parse_channels(text: str) -> Tuple[int, ...]:
    channels = tuple(int(part) for part in text.split(",") if part.strip() != "")
    if len(channels) < 1:
        raise ValueError("--channels must list at least one index")
    return channels


def split_for_clip(path: Path) -> str:
    """Use a train/dev/test directory in the path when present, else hash the filename."""
    for part in path.parts:
        if part in ("train", "dev", "test"):
            return part
    return assign_split(path.name)


def _to_fs(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    if fs_in == fs_out:
        return x
    return resample_poly(x, fs_out, fs_in, axis=0)


def build_device_floor(device_floor_path: Path, out_dir: Path, channels: Tuple[int, ...]) -> np.ndarray:
    print(f"[step 1] device floor <- {device_floor_path} channels={list(channels)}")
    x, fs_in = sf.read(str(device_floor_path), dtype="float64", always_2d=True)
    if max(channels) >= x.shape[1]:
        raise ValueError(f"{device_floor_path} has {x.shape[1]} channels, cannot take {list(channels)}")
    X = x[:, list(channels)]
    X = _to_fs(X, fs_in, FS)
    X = declick_limiter(X, FS, block_s=1.0, ceiling_db_over_median=10.0)
    out_path = out_dir / "device_floor.wav"
    sf.write(str(out_path), X, FS)
    print(f"[step 1] wrote {out_path}  shape={X.shape} dur={len(X) / FS:.1f}s")
    return X


def build_mono_bank(clips_dir: Path, out_dir: Path, skip: Tuple[Path, ...] = ()) -> List[Dict]:
    skip_resolved = {path.resolve() for path in skip}
    paths = [path for path in sorted(clips_dir.rglob("*.wav")) if path.resolve() not in skip_resolved]
    print(f"[step 1] found {len(paths)} mono clips under {clips_dir}")

    mono_root = out_dir / "mono"
    for split in ("train", "dev", "test"):
        (mono_root / split).mkdir(parents=True, exist_ok=True)

    counters: Dict[str, int] = {}
    index: List[Dict] = []
    n_dropped = 0
    for path in tqdm(paths, desc="step 1 clips", unit="clip"):
        x, fs_in = sf.read(str(path), dtype="float64", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        x = _to_fs(x, fs_in, FS)

        dur_s = len(x) / FS
        rms_dbfs = 20.0 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
        if dur_s < MIN_CLIP_DUR_S or rms_dbfs < MIN_CLIP_RMS_DBFS:
            n_dropped += 1
            continue

        flatness = spectral_flatness(x, FS)
        role = "diffuse" if flatness >= FLATNESS_ROLE_THRESHOLD else "point"
        category = path.stem.rsplit(" (", 1)[0].strip() if " (" in path.stem else path.stem
        split = split_for_clip(path)

        counters[category] = counters.get(category, 0) + 1
        clip_id = f"{category}_{counters[category]:04d}"
        rel_path = mono_root / split / f"{clip_id}.wav"

        x_norm = loudness_normalize(x, CLIP_TARGET_DBFS)
        sf.write(str(rel_path), x_norm, FS)

        index.append(
            {
                "clip_id": clip_id,
                "path": to_relative(rel_path),
                "split": split,
                "role": role,
                "flatness": flatness,
                "rms_dbfs_orig": float(rms_dbfs),
                "dur_s": float(dur_s),
                "category": category,
                "orig_name": path.name,
            }
        )

    print(f"[step 1] kept {len(index)} clips, dropped {n_dropped} degenerate clips (rms<{MIN_CLIP_RMS_DBFS}dBFS or dur<{MIN_CLIP_DUR_S}s)")
    n_diffuse = sum(1 for r in index if r["role"] == "diffuse")
    n_point = len(index) - n_diffuse
    print(f"[step 1] routed by flatness (threshold={FLATNESS_ROLE_THRESHOLD}): {n_diffuse} diffuse, {n_point} point-source")
    for split in ("train", "dev", "test"):
        print(f"  split={split}: {sum(1 for r in index if r['split'] == split)} clips")
    return index


def write_silence_target(out_dir: Path) -> Path:
    n = int(SILENCE_TARGET_DUR_S * FS)
    path = out_dir / "silence_target.wav"
    sf.write(str(path), np.zeros(n, dtype=np.float32), FS)
    print(f"[step 1] wrote {path}  dur={SILENCE_TARGET_DUR_S:.0f}s (shared null-direction target)")
    return path


def write_index(index: List[Dict], out_dir: Path) -> Path:
    path = out_dir / "noise_index.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row in index:
            f.write(json.dumps(row) + "\n")
    print(f"[step 1] wrote {len(index)} rows -> {path}")
    return path


def write_ltas(device_floor: np.ndarray, index: List[Dict], out_dir: Path) -> Path:
    """Long-term spectral shape of each noise pool, for reference. Rendering does not read it."""
    ltas: Dict[str, Dict] = {"device_floor": band_shape_db(device_floor[:, 0], FS, DEFAULT_BANDS_HZ)}
    for role in ("diffuse", "point"):
        rows = [r for r in index if r["role"] == role][:40]
        segs = []
        for r in rows:
            clip_path = out_dir / "mono" / r["split"] / f"{r['clip_id']}.wav"
            x, _ = sf.read(str(clip_path), dtype="float64")
            segs.append(x)
        if segs:
            ltas[role] = band_shape_db(np.concatenate(segs), FS, DEFAULT_BANDS_HZ)
    path = out_dir / "ltas.json"
    path.write_text(json.dumps(ltas, indent=2), encoding="utf-8")
    print(f"[step 1] wrote {path}")
    return path


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device_floor = build_device_floor(args.device_floor, args.out_dir, parse_channels(args.channels))
    index = build_mono_bank(args.clips_dir, args.out_dir, skip=(args.device_floor,))
    write_silence_target(args.out_dir)
    write_index(index, args.out_dir)
    write_ltas(device_floor, index, args.out_dir)
    print("\n[step 1] done")


if __name__ == "__main__":
    main()
