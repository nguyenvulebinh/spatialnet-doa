#!/usr/bin/env python
"""Optional check after step 3: files, clipping, SNR/SIR, and angle labels.

The angle check compares each target's expected per-microphone delay (exact near-field
distance, same geometry the renderer uses) against the delay measured from an anechoic
impulse at that position. A mismatch means ``theta_deg`` does not match the rendered audio.

Usage:
    python scripts/check_dataset.py --splits train dev test
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pyroomacoustics as pra
import soundfile as sf
from tqdm import tqdm

from synth.paths import MANIFESTS_ROOT, from_relative
from synth.render import mic_array_xyz, member_xyz

SNR_TOLERANCE_DB = 1.0
SIR_TOLERANCE_DB = 1.0
CLIP_PEAK_THRESHOLD = 0.999
TDOA_TOLERANCE_SAMPLES = 0.5  # expected and measured delays usually agree within 0.15 samples
SOUND_SPEED = 343.0
_CROSS_CORR_MAX_LAG = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifests-dir", type=Path, default=MANIFESTS_ROOT)
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    parser.add_argument("--report", type=Path, default=MANIFESTS_ROOT / "check_report.json")
    return parser.parse_args()


def _load_manifest_rows(manifests_dir: Path, split: str) -> List[Dict]:
    path = manifests_dir / f"{split}.jsonl"
    if not path.is_file():
        print(f"[check] {path} missing, skipping split {split!r}")
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def check_file_existence(rows: List[Dict]) -> int:
    missing = 0
    for row in tqdm(rows, desc="schema/file-existence check", unit="row"):
        for key in ("mixture_path", "target_dp_path", "scene_json"):
            if not from_relative(row[key]).is_file():
                missing += 1
                print(f"  [FAIL] {row['session_id']}/spk{row['spk_idx']:02d}: missing {key}={row[key]}")
        if row.get("is_null"):
            continue  # null-direction rows have no speech of their own
        if not Path(row["source_audio"]).is_file():
            missing += 1
            print(f"  [FAIL] {row['session_id']}/spk{row['spk_idx']:02d}: missing source_audio={row['source_audio']}")
    return missing


def _theoretical_tdoa_samples(row: Dict, scene: Dict, fs: int) -> np.ndarray:
    """Expected per-microphone delay relative to mic 0, from the exact source-to-mic distance."""
    yaw_rad = math.radians(scene["array_yaw_deg"])
    mics_abs = mic_array_xyz(scene["mic_center"], yaw_rad, scene["mics_m"])
    xyz = member_xyz(scene["mic_center"], yaw_rad, row["theta_deg"], row["r_m"], row["z_m"])
    dist = np.linalg.norm(mics_abs - np.asarray(xyz), axis=1)
    tau_samples = dist / SOUND_SPEED * fs
    return tau_samples - tau_samples[0]


def _cross_corr_lag(a: np.ndarray, b: np.ndarray, max_lag: int = _CROSS_CORR_MAX_LAG) -> float:
    """Sub-sample lag of `a` relative to `b`: cross-correlation peak with parabolic interpolation."""
    corr = np.correlate(a, b, mode="full")
    center = len(b) - 1
    lo, hi = max(0, center - max_lag), min(len(corr), center + max_lag + 1)
    peak_idx = int(np.argmax(corr[lo:hi])) + lo
    lag = float(peak_idx - center)
    if 0 < peak_idx < len(corr) - 1:
        y0, y1, y2 = corr[peak_idx - 1], corr[peak_idx], corr[peak_idx + 1]
        denom = y0 - 2 * y1 + y2
        if abs(denom) > 1e-9:
            lag += 0.5 * (y0 - y2) / denom
    return lag


def _empirical_tdoa_samples(row: Dict, scene: Dict, fs: int) -> np.ndarray:
    """Measured per-microphone delay of an anechoic impulse at this speaker's position."""
    yaw_rad = math.radians(scene["array_yaw_deg"])
    mics_abs = mic_array_xyz(scene["mic_center"], yaw_rad, scene["mics_m"])
    xyz = member_xyz(scene["mic_center"], yaw_rad, row["theta_deg"], row["r_m"], row["z_m"])
    impulse = np.zeros(int(fs * 0.05), dtype=np.float32)
    impulse[0] = 1.0
    room = pra.ShoeBox(scene["room"], fs=fs, materials=pra.Material(0.99), max_order=0)
    room.add_microphone_array(mics_abs.T)
    room.add_source(xyz, signal=impulse)
    room.simulate()
    ir = np.asarray(room.mic_array.signals)
    return np.array([_cross_corr_lag(ir[i], ir[0]) for i in range(ir.shape[0])])


def check_sessions(rows: List[Dict]) -> Dict[str, int]:
    """Per session: clipping, measured vs requested SNR/SIR, and the delay check for every
    target row."""
    by_scene: Dict[str, List[Dict]] = defaultdict(list)
    for row in rows:
        by_scene[row["scene_json"]].append(row)

    counts = {"sessions": 0, "clipped": 0, "snr_off": 0, "sir_off": 0, "tdoa_mismatch": 0}
    for scene_json_rel, member_rows in tqdm(by_scene.items(), desc="per-session checks", unit="session"):
        scene_path = from_relative(scene_json_rel)
        if not scene_path.is_file():
            print(f"  [FAIL] missing scene.json: {scene_json_rel}")
            continue
        scene = json.loads(scene_path.read_text(encoding="utf-8"))
        counts["sessions"] += 1

        mix_path = from_relative(scene["mixture_path"])
        mix, fs = sf.read(mix_path, always_2d=True)  # [T, M]
        peak = float(np.max(np.abs(mix)))
        if peak >= CLIP_PEAK_THRESHOLD:
            counts["clipped"] += 1
            print(f"  [WARN] {scene['session_id']}: mixture peak={peak:.4f} (possible clipping)")

        snr_err = abs(scene["measured_snr_db"] - scene["snr_db"])
        if snr_err > SNR_TOLERANCE_DB:
            counts["snr_off"] += 1
            print(f"  [WARN] {scene['session_id']}: |measured_snr - snr| = {snr_err:.2f} dB > {SNR_TOLERANCE_DB} dB")

        if scene.get("sir_db") is not None and scene.get("measured_sir_db") is not None:
            sir_err = abs(scene["measured_sir_db"] - scene["sir_db"])
            if sir_err > SIR_TOLERANCE_DB:
                counts["sir_off"] += 1
                print(f"  [WARN] {scene['session_id']}: |measured_sir - sir| = {sir_err:.2f} dB > {SIR_TOLERANCE_DB} dB")

        for row in member_rows:
            if row.get("is_null"):
                continue  # no speaker at a null direction
            theoretical = _theoretical_tdoa_samples(row, scene, fs)
            empirical = _empirical_tdoa_samples(row, scene, fs)
            max_err = float(np.max(np.abs(theoretical - empirical)))
            if max_err > TDOA_TOLERANCE_SAMPLES:
                counts["tdoa_mismatch"] += 1
                print(
                    f"  [FAIL] {row['session_id']} spk{row['spk_idx']:02d} theta={row['theta_deg']:.1f}: "
                    f"TDOA mismatch {max_err:.2f} samples (theoretical={theoretical.round(2).tolist()}, "
                    f"empirical={empirical.round(2).tolist()}) -- theta_deg does not match the rendered geometry"
                )
    return counts


def main() -> None:
    args = parse_args()
    report: Dict = {"splits": {}}

    for split in args.splits:
        rows = _load_manifest_rows(args.manifests_dir, split)
        if not rows:
            continue
        print(f"\n=== {split}: {len(rows)} manifest rows ===")
        missing = check_file_existence(rows)
        counts = check_sessions(rows)
        counts["missing_files"] = missing
        counts["n_rows"] = len(rows)
        report["splits"][split] = counts
        print(f"[check] {split} summary: {counts}")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[check] wrote report to {args.report}")

    any_fail = any(
        s.get("missing_files", 0) > 0 or s.get("tdoa_mismatch", 0) > 0 for s in report["splits"].values()
    )
    if any_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
