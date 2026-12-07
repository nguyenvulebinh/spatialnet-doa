"""Path constants and helpers shared by the data steps and the training loader.

Speech in a session plan is stored as an absolute path. Everything the pipeline writes
(noise banks, mixtures, stems, session JSON, manifests) is stored relative to
``DATA_BIN_ROOT`` so the output tree can move. ``rm -rf data-bin/doa_synthetic`` resets it:

    data-bin/doa_synthetic/
    |-- noise/                         step 1: device floor, mono clips, index
    |-- manifests/                     step 2: session_plan.jsonl; step 3: train/dev/test.jsonl
    `-- sessions/{split}/{corpus}/{shard}/{session}/   step 3: audio + session JSON

``{shard}`` (see ``session_shard``) keeps any one directory to a few hundred sessions.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Union

StrOrPath = Union[str, "Path"]

# spatialnet-doa/synth/paths.py -> parents[0]=synth, [1]=project root
REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_BIN_ROOT = REPO_ROOT / "data-bin"

DOA_SYNTH_ROOT = DATA_BIN_ROOT / "doa_synthetic"
MANIFESTS_ROOT = DOA_SYNTH_ROOT / "manifests"
NOISE_ROOT = DOA_SYNTH_ROOT / "noise"
SESSIONS_ROOT = DOA_SYNTH_ROOT / "sessions"

SESSION_PLAN_PATH = MANIFESTS_ROOT / "session_plan.jsonl"

# Bundled inputs so the pipeline runs without an external corpus or device recording.
SAMPLES_ROOT = REPO_ROOT / "samples"
SAMPLE_MANIFEST = SAMPLES_ROOT / "speech" / "manifest.jsonl"
SAMPLE_GEO = SAMPLES_ROOT / "geo" / "square_66mm.json"
SAMPLE_NOISE_DIR = SAMPLES_ROOT / "noise"
SAMPLE_DEVICE_FLOOR = SAMPLE_NOISE_DIR / "device_floor.wav"

FS = 16000


def ensure_output_dirs() -> None:
    """Create the generated-data output roots (idempotent)."""
    for root in (MANIFESTS_ROOT, NOISE_ROOT, SESSIONS_ROOT):
        root.mkdir(parents=True, exist_ok=True)


def session_shard(session_stem: str) -> str:
    """Two hex characters, stable per session, giving 256 roughly even buckets."""
    return hashlib.sha1(session_stem.encode("utf-8")).hexdigest()[:2]


def to_relative(path: StrOrPath) -> str:
    """Serialize a path generated under `DATA_BIN_ROOT` as a POSIX string relative to it."""
    p = Path(path)
    if not p.is_absolute():
        return p.as_posix()
    return p.resolve().relative_to(DATA_BIN_ROOT.resolve()).as_posix()


def from_relative(rel_path: StrOrPath) -> Path:
    """Inverse of `to_relative()`: turn a `data-bin/`-relative path back into an absolute one."""
    return DATA_BIN_ROOT / Path(rel_path)
