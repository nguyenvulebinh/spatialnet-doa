"""LRS2/LRS3 adapter: label CSVs to ``Utterance`` pools for step 2.

Expected layout (place the corpora or symlinks there):

- ``data-bin/lrs2/labels/lrs2_{train,val,test}_transcript_lengths_seg24s.csv``
- ``data-bin/lrs3/autoavsr_root_dir/labels/lrs3_{train,test}_transcript_lengths_seg24s.csv``
- media under ``data-bin/lrs2/lrs2/`` and ``data-bin/lrs3/lrs3/``

Each CSV row is ``corpus,rel_video_path,n_video_frames,token_ids``. Only the wav next to each
listed video is used. Transcripts are read from the sibling ``*_text_seg24s/`` tree when
present. The folder above each clip is the speaker id.

``dur_s`` is ``n_video_frames / 25``, at most one frame shorter than the wav. Planning uses
it only to place start times; rendering reads the real wav length, so nothing is truncated.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd
from tqdm import tqdm

from synth.corpus import Utterance
from synth.paths import DATA_BIN_ROOT

VIDEO_FPS = 25.0

LRS2_ROOT = DATA_BIN_ROOT / "lrs2"
LRS3_ROOT = DATA_BIN_ROOT / "lrs3"
_LRS2_LABELS = LRS2_ROOT / "labels"
_LRS3_LABELS = LRS3_ROOT / "autoavsr_root_dir" / "labels"

# Train: LRS2 main+pretrain and LRS3 pretrain+trainval (each already one CSV).
# Dev: LRS2 val. Test: LRS2 test and LRS3 test. No speaker appears in two partitions.
SPLIT_POOLS = {
    "train": [
        ("lrs2", _LRS2_LABELS / "lrs2_train_transcript_lengths_seg24s.csv"),
        ("lrs3", _LRS3_LABELS / "lrs3_train_transcript_lengths_seg24s.csv"),
    ],
    "dev": [
        ("lrs2", _LRS2_LABELS / "lrs2_val_transcript_lengths_seg24s.csv"),
    ],
    "test": [
        ("lrs2", _LRS2_LABELS / "lrs2_test_transcript_lengths_seg24s.csv"),
        ("lrs3", _LRS3_LABELS / "lrs3_test_transcript_lengths_seg24s.csv"),
    ],
}

# Root that each CSV's relative media path is relative to.
_CORPUS_MEDIA_ROOT = {
    "lrs2": LRS2_ROOT / "lrs2",
    "lrs3": LRS3_ROOT / "lrs3",
}


def _text_path_for(media_root: Path, rel_video: str) -> Path:
    parts = rel_video.split("/")
    parts[0] = parts[0].replace("_video_seg24s", "_text_seg24s")
    rel_text = "/".join(parts).rsplit(".", 1)[0] + ".txt"
    return media_root / rel_text


def _load_one_csv(corpus: str, csv_path: Path, desc: str) -> List[Utterance]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"missing label csv: {csv_path}")
    media_root = _CORPUS_MEDIA_ROOT[corpus]
    df = pd.read_csv(csv_path, header=None, names=["corpus", "rel_video", "n_frames", "tokens"])

    out: List[Utterance] = []
    for row in tqdm(df.itertuples(index=False), total=len(df), desc=desc, unit="utt"):
        rel_video = row.rel_video
        parts = rel_video.split("/")
        speaker, filename = parts[2], parts[3]
        audio_path = (media_root / rel_video).with_suffix(".wav")
        text_path = _text_path_for(media_root, rel_video)
        text = text_path.read_text(encoding="utf-8").strip() if text_path.is_file() else ""

        out.append(
            Utterance(
                corpus=corpus,
                speaker=speaker,
                utt_id=filename.rsplit(".", 1)[0],
                source_audio=str(audio_path.resolve()),
                text=text,
                dur_s=float(row.n_frames) / VIDEO_FPS,
            )
        )
    return out


def load_corpus_pool(split: str, corpus: str) -> List[Utterance]:
    """Load one ``(split, corpus)`` pool. Sessions never mix corpora."""
    if split not in SPLIT_POOLS:
        raise ValueError(f"unknown split: {split!r}, expected one of {list(SPLIT_POOLS)}")
    for pool_corpus, csv_path in SPLIT_POOLS[split]:
        if pool_corpus == corpus:
            return _load_one_csv(corpus, csv_path, desc=f"lrs[{split}/{corpus}]")
    raise ValueError(f"no pool for split={split!r} corpus={corpus!r}")
