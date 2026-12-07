#!/usr/bin/env python
"""Write the bundled speech, noise, and geometry under ``samples/``.

The clips are synthetic: short voiced tones for speech, noise and a tone for the clip pool,
and a four-channel floor matching the 66 mm square. Regenerating them downloads nothing.
Safe to re-run: it overwrites ``samples/`` only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synth.paths import FS, SAMPLES_ROOT

# Four microphones on a 66 mm square, in meters, array frame.
SQUARE_66MM_MICS = [
    [0.033, -0.033, 0.0],
    [0.033, 0.033, 0.0],
    [-0.033, 0.033, 0.0],
    [-0.033, -0.033, 0.0],
]

# Four speakers per split. A session draws 2-4 speakers and drops the pool if fewer
# remain than that draw, so two clips are not enough to guarantee a dev session.
SPEECH = [
    ("train", "s0", 180.0),
    ("train", "s1", 220.0),
    ("train", "s2", 260.0),
    ("train", "s3", 320.0),
    ("dev", "s4", 200.0),
    ("dev", "s5", 240.0),
    ("dev", "s6", 280.0),
    ("dev", "s7", 330.0),
    ("test", "s8", 190.0),
    ("test", "s9", 230.0),
    ("test", "s10", 300.0),
    ("test", "s11", 360.0),
]


def _tone(freq_hz: float, n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / FS
    harmonic = np.sin(2 * np.pi * freq_hz * t) + 0.3 * np.sin(2 * np.pi * 2 * freq_hz * t)
    window = np.hanning(n).astype(np.float64)
    voiced = 0.2 * harmonic * window
    return (voiced + 0.01 * rng.standard_normal(n)).astype(np.float32)


def write_speech(root: Path) -> None:
    speech = root / "speech"
    rng = np.random.default_rng(0)
    rows = []
    for split, speaker, freq in SPEECH:
        n = int(1.5 * FS)
        audio_rel = Path(split) / f"{speaker}.wav"
        path = speech / audio_rel
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), _tone(freq, n, rng), FS)
        rows.append(
            {
                "split": split,
                "audio": audio_rel.as_posix(),
                "speaker": speaker,
                "id": speaker,
                "text": "",
                "dur_s": 1.5,
                "corpus": "sample",
            }
        )
    manifest = speech / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"[make_sample_corpus] wrote {manifest} ({len(rows)} clips)")


def write_noise(root: Path) -> None:
    noise = root / "noise"
    rng = np.random.default_rng(1)
    n_floor = 4 * FS
    shared = rng.standard_normal(n_floor)
    floor = np.stack([0.7 * shared + 0.3 * rng.standard_normal(n_floor) for _ in range(4)], axis=1)
    floor = (0.02 * floor).astype(np.float32)
    sf.write(str(noise / "device_floor.wav"), floor, FS)

    n_clip = 2 * FS
    for split in ("train", "dev", "test"):
        out = noise / split
        out.mkdir(parents=True, exist_ok=True)
        diffuse = (0.05 * rng.standard_normal(n_clip)).astype(np.float32)
        t = np.arange(n_clip) / FS
        point = (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        sf.write(str(out / "diffuse_00.wav"), diffuse, FS)
        sf.write(str(out / "point_00.wav"), point, FS)
    print(f"[make_sample_corpus] wrote {noise}")


def write_geo(root: Path) -> None:
    geo = {
        "name": "square_66mm",
        "fs": FS,
        "mics_m": SQUARE_66MM_MICS,
        "common_tilt": -0.45,
    }
    path = root / "geo" / "square_66mm.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(geo, indent=2) + "\n", encoding="utf-8")
    print(f"[make_sample_corpus] wrote {path}")


def main() -> None:
    SAMPLES_ROOT.mkdir(parents=True, exist_ok=True)
    write_speech(SAMPLES_ROOT)
    write_noise(SAMPLES_ROOT)
    write_geo(SAMPLES_ROOT)


if __name__ == "__main__":
    main()
