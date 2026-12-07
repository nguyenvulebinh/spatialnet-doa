"""Hugging Face ``datasets`` loader for DOA-conditioned SpatialNet.

Manifest rows (``data-bin/doa_synthetic/manifests/{train,dev,test}.jsonl``) are loaded into a
``datasets.DatasetDict``. ``mixture_path`` and ``target_dp_path`` are decoded lazily.
``prepare_batch`` crops them into tensors. ``DoaDataCollator`` pads a batch. The model
conditions on the angle only. ``channels_for_manifest`` reads the length of ``mics_m`` so
training can size the encoder; the coordinates themselves are not model inputs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from datasets import Audio, DatasetDict, load_dataset

from synth.paths import from_relative

SAMPLE_RATE = 16000


def channels_for_manifest(manifests_dir: Path) -> Optional[List[int]]:
    """``0 .. M-1`` from the first manifest row that stores ``mics_m``.

    Returns ``None`` when no row has ``mics_m``. ``M`` is the microphone count of the array
    that rendered the mixture.
    """
    manifests_dir = Path(manifests_dir)
    for split in ("train", "dev", "test"):
        path = manifests_dir / f"{split}.jsonl"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                mics = json.loads(line).get("mics_m")
                if mics:
                    return list(range(len(mics)))
    return None


def resolve_paths(example: Dict) -> Dict:
    """Rewrite manifest-relative `mixture_path`/`target_dp_path` to absolute paths.

    Used via `.map(resolve_paths)`.
    """
    example = dict(example)
    example["mixture_path"] = str(from_relative(example["mixture_path"]))
    example["target_dp_path"] = str(from_relative(example["target_dp_path"]))
    return example


def load_doa_dataset(manifests_dir: Path, sample_rate: int = SAMPLE_RATE) -> DatasetDict:
    """Load `{train,dev,test}.jsonl` under `manifests_dir` into a lazily-decoded DatasetDict.

    Each split is loaded via its own `load_dataset` call (rather than one call sharing a
    `data_files={split: path, ...}` dict) so that optional, often-all-`null` columns like
    `sir_db`/`grid_cell` (present with real values only in some splits, e.g. `test.jsonl`'s
    grid sessions) get their own per-split schema instead of datasets inferring one shared
    schema from whichever split happens to be read first and failing to cast the others.
    """
    manifests_dir = Path(manifests_dir)
    splits = {}
    for split in ("train", "dev", "test"):
        path = manifests_dir / f"{split}.jsonl"
        if path.exists():
            splits[split] = load_dataset("json", data_files=str(path), split="train")
    if not splits:
        raise FileNotFoundError(f"no {{train,dev,test}}.jsonl found under {manifests_dir}")

    ds = DatasetDict(splits)
    ds = ds.map(resolve_paths)
    ds = ds.cast_column("mixture_path", Audio(sampling_rate=sample_rate))
    ds = ds.cast_column("target_dp_path", Audio(sampling_rate=sample_rate))
    return ds


def _decode(audio) -> torch.Tensor:
    """`datasets.Audio` decoded value -> Tensor[C, T], float32 (channel-first)."""
    return audio.get_all_samples().data.to(torch.float32)


def _random_crop(mixture: torch.Tensor, target: torch.Tensor, crop_len: int, start_s: float, dur_s: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """A random `crop_len`-sample window guaranteed to overlap `[start_s, start_s+dur_s)`,
    or the whole (zero-padded) utterance if it's shorter than `crop_len`."""
    total_len = min(mixture.shape[-1], target.shape[-1])
    mixture, target = mixture[..., :total_len], target[..., :total_len]

    if total_len <= crop_len:
        pad = crop_len - total_len
        mixture = F.pad(mixture, (0, pad))
        target = F.pad(target, (0, pad))
        return mixture, target

    active_start = max(0, int(round(start_s * SAMPLE_RATE)))
    active_end = min(total_len, int(round((start_s + dur_s) * SAMPLE_RATE)))
    if active_end <= active_start:
        active_start, active_end = 0, total_len  # degenerate metadata fallback

    max_offset = total_len - crop_len
    lo = max(0, active_start - crop_len + 1)
    hi = min(max_offset, active_end - 1)
    if hi < lo:  # shouldn't happen for well-formed metadata, but stay safe
        lo, hi = max(0, min(lo, max_offset)), max(0, min(max(hi, lo), max_offset))
    offset = int(torch.randint(lo, hi + 1, (1,)).item())

    mixture = mixture[..., offset:offset + crop_len]
    target = target[..., offset:offset + crop_len]
    return mixture, target


def prepare_batch(batch: Dict[str, list], split: str, crop_s: float) -> Dict[str, list]:
    """Turn a raw decoded batch into per-example tensors (used via `.with_transform`).

    Args:
        batch: dict of parallel lists, as `datasets` hands to a batched transform.
        split: "train" enables random cropping; "dev"/"test" keep full utterance length.
        crop_s: training crop window length, in seconds.

    Returns:
        dict of parallel lists: "mixture": Tensor[C, T_crop], "target": Tensor[T_crop],
        "theta_deg": Tensor[] (scalar), "is_null": bool.

    The angle is read from `theta_query_deg` when present (the jittered label given to the
    model), otherwise `theta_deg`. `is_null` marks a query at an empty direction whose target
    is silence; it defaults to `False` when the column is absent.
    """
    crop_len = int(round(crop_s * SAMPLE_RATE))
    theta_col = "theta_query_deg" if "theta_query_deg" in batch else "theta_deg"
    n = len(batch[theta_col])

    mixtures: List[torch.Tensor] = []
    targets: List[torch.Tensor] = []
    thetas: List[torch.Tensor] = []
    is_nulls: List[bool] = []
    for i in range(n):
        mixture = _decode(batch["mixture_path"][i])  # [C, T]
        target = _decode(batch["target_dp_path"][i])[0]  # [T] (mono -> drop channel dim)

        if split == "train":
            mixture, target = _random_crop(
                mixture,
                target,
                crop_len=crop_len,
                start_s=float(batch["start_s"][i]),
                dur_s=float(batch["dur_s"][i]),
            )
        else:
            total_len = min(mixture.shape[-1], target.shape[-1])
            mixture, target = mixture[..., :total_len], target[..., :total_len]

        mixtures.append(mixture)
        targets.append(target)
        thetas.append(torch.tensor(float(batch[theta_col][i]), dtype=torch.float32))
        is_nulls.append(bool(batch["is_null"][i]) if "is_null" in batch else False)

    return {"mixture": mixtures, "target": targets, "theta_deg": thetas, "is_null": is_nulls}


class DoaDataCollator:
    """Pads a list of `prepare_batch`-produced examples to the batch's max length."""

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        lengths = [f["mixture"].shape[-1] for f in features]
        T_max = max(lengths)
        C = features[0]["mixture"].shape[0]
        B = len(features)

        mixture = torch.zeros(B, C, T_max, dtype=torch.float32)
        target = torch.zeros(B, T_max, dtype=torch.float32)
        theta_deg = torch.zeros(B, dtype=torch.float32)
        is_null = torch.zeros(B, dtype=torch.bool)

        for i, f in enumerate(features):
            T = f["mixture"].shape[-1]
            mixture[i, :, :T] = f["mixture"]
            target[i, :T] = f["target"]
            theta_deg[i] = f["theta_deg"]
            is_null[i] = bool(f.get("is_null", False))

        return {
            "mixture": mixture,
            "target": target,
            "theta_deg": theta_deg,
            "is_null": is_null,
            "lengths": torch.tensor(lengths, dtype=torch.int64),
        }
