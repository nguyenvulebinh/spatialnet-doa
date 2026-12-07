"""Utterance pools for the planner.

A corpus is a JSONL manifest. One row:

- ``split``: ``train``, ``dev``, or ``test``
- ``audio``: mono wav, relative to the manifest file or absolute
- ``speaker``: sessions never mix two clips that share this id
- ``text``: optional, copied into session metadata
- ``dur_s``: optional; read from the wav when omitted
- ``id``: optional utterance id; default is the wav stem
- ``corpus``: optional pool name; default ``speech``

Any sample rate is resampled to 16 kHz at render time. ``synth.lrs`` fills the same
``Utterance`` type from the LRS2/LRS3 label CSVs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import soundfile as sf


@dataclass(frozen=True)
class Utterance:
    corpus: str
    speaker: str
    utt_id: str
    source_audio: str  # absolute path
    text: str
    dur_s: float


def _duration_s(audio: Path, declared: object) -> float:
    if declared is not None and declared != "":
        return float(declared)
    info = sf.info(str(audio))
    if info.samplerate <= 0:
        raise ValueError(f"bad sample rate in {audio}")
    return float(info.frames) / float(info.samplerate)


def load_manifest(path: Path) -> Dict[Tuple[str, str], List[Utterance]]:
    """Group manifest rows by ``(split, corpus)``, ordered train, dev, test, then corpus."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing speech manifest: {path}")

    grouped: Dict[Tuple[str, str], List[Utterance]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            split = row["split"]
            if split not in ("train", "dev", "test"):
                raise ValueError(f"{path}:{line_no}: split must be train, dev, or test")
            audio = Path(row["audio"])
            if not audio.is_absolute():
                audio = (path.parent / audio).resolve()
            if not audio.is_file():
                raise FileNotFoundError(f"{path}:{line_no}: missing audio {audio}")
            corpus = str(row.get("corpus") or "speech")
            utt = Utterance(
                corpus=corpus,
                speaker=str(row["speaker"]),
                utt_id=str(row.get("id") or audio.stem),
                source_audio=str(audio),
                text=str(row.get("text") or ""),
                dur_s=_duration_s(audio, row.get("dur_s")),
            )
            grouped.setdefault((split, corpus), []).append(utt)

    order = {"train": 0, "dev": 1, "test": 2}
    return dict(sorted(grouped.items(), key=lambda item: (order.get(item[0][0], 9), item[0][1])))
