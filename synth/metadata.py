"""Step 3 output: write one rendered session to disk and return its manifest rows.

Per session directory:

- ``mixture.wav``: M channels, one per microphone
- ``spk{k}_dp.wav``: direct-path target of speaker ``k`` at mic 0
- ``scene.json``: the full plan row plus render results
- ``spk{k}_dp.json``: the manifest row for speaker ``k``

Train/dev sessions contribute one row per speaker; test sessions only the target. Each
session also contributes one null-direction row whose target is silence.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import soundfile as sf

from synth.paths import FS, SESSIONS_ROOT, session_shard, to_relative
from synth.planner import SessionPlanRow
from synth.render import RenderResult
from synth.room_noise import SILENCE_TARGET_PATH

NULL_SPK_IDX = -1  # spk_idx of the null-direction manifest row


def mixture_stem_name(row: SessionPlanRow) -> str:
    thetas = "_".join(f"{m.theta_deg:.0f}" for m in row.members)
    return f"mix_{row.session_id}_{len(row.members)}spk_{thetas}"


def session_paths(row: SessionPlanRow) -> Tuple[Path, Path]:
    """Return ``(mixture_wav_path, session_dir)`` under
    ``data-bin/doa_synthetic/sessions/{split}/{corpus}/{shard}/{stem}/``."""
    stem = mixture_stem_name(row)
    shard = session_shard(stem)
    session_dir = SESSIONS_ROOT / row.split / row.corpus / shard / stem
    return session_dir / "mixture.wav", session_dir


def _co_speakers(row: SessionPlanRow, exclude_idx: Optional[int]) -> List[Dict]:
    return [
        {"spk_idx": m.idx, "theta_deg": m.theta_deg, "start_s": m.start_s, "dur_s": m.dur_s}
        for m in row.members
        if m.idx != exclude_idx
    ]


def _scene_fields(row: SessionPlanRow, measured_snr_db: float) -> Dict:
    return {
        "n_speakers": len(row.members),
        "rt60_s": row.rt60_s,
        "snr_db": row.snr_db,
        "measured_snr_db": measured_snr_db,
        "sir_db": row.sir_db,
        "grid_cell": row.grid_cell,
        "room": row.room,
        "mic_center": row.mic_center,
        "array_yaw_deg": row.array_yaw_deg,
        "mics_m": row.mics_m,
        "geo_source": row.geo_source,
    }


def _build_null_row(row: SessionPlanRow, measured_snr_db: float, mixture_rel: str, scene_json_rel: str, session_duration_s: float) -> Dict:
    """A query at an empty direction. It reuses the rendered mixture and the shared silence
    target from step 1, so it costs one manifest row and no extra audio."""
    out = {
        "session_id": row.session_id,
        "split": row.split,
        "spk_idx": NULL_SPK_IDX,
        "corpus": row.corpus,
        "source_audio": None,
        "text": "",
        "theta_deg": row.null_theta_deg,
        "theta_query_deg": row.null_theta_deg,
        "r_m": None,
        "z_m": None,
        "start_s": 0.0,
        "dur_s": session_duration_s,
        "mixture_path": mixture_rel,
        "target_dp_path": to_relative(SILENCE_TARGET_PATH),
        "scene_json": scene_json_rel,
        "co_speakers": _co_speakers(row, exclude_idx=None),
    }
    out.update(_scene_fields(row, measured_snr_db))
    out["is_null"] = True
    return out


def read_existing_manifest_rows(row: SessionPlanRow) -> Optional[List[Dict]]:
    """Resume: rebuild this session's manifest rows from disk if its outputs are complete.

    Returns ``None`` if anything is missing; the caller then renders the session.
    """
    mixture_wav, session_dir = session_paths(row)
    scene_json_path = session_dir / "scene.json"
    if not mixture_wav.is_file() or not scene_json_path.is_file():
        return None

    try:
        scene = json.loads(scene_json_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    scene_json_rel = to_relative(scene_json_path)
    mixture_rel = scene["mixture_path"]

    target_indices = [row.target_member_idx] if row.target_member_idx is not None else [m.idx for m in row.members]
    rows_out: List[Dict] = []
    for idx in target_indices:
        spk_json_path = session_dir / f"spk{idx:02d}_dp.json"
        if not spk_json_path.is_file():
            return None
        try:
            rows_out.append(json.loads(spk_json_path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            return None

    if row.null_theta_deg is not None:
        rows_out.append(_build_null_row(row, scene["measured_snr_db"], mixture_rel, scene_json_rel, scene["session_duration_s"]))
    return rows_out


def write_session_outputs(row: SessionPlanRow, result: RenderResult, fs: int = FS) -> List[Dict]:
    """Write every output file for one rendered session and return its manifest rows."""
    mixture_wav, session_dir = session_paths(row)
    session_dir.mkdir(parents=True, exist_ok=True)

    sf.write(mixture_wav, result.mixture.T, fs)
    mixture_rel = to_relative(mixture_wav)

    spk_dp_rel: Dict[int, str] = {}
    for idx, stem in result.dp_stems.items():
        wav_path = session_dir / f"spk{idx:02d}_dp.wav"
        sf.write(wav_path, stem, fs)
        spk_dp_rel[idx] = to_relative(wav_path)

    scene_json_path = session_dir / "scene.json"
    scene_dict = row.to_json_dict()
    scene_dict.update(
        {
            "fs": fs,
            "session_duration_s": result.session_duration_s,
            "absorption": result.absorption,
            "max_order": result.max_order,
            "measured_snr_db": result.measured_snr_db,
            "measured_sir_db": result.measured_sir_db,
            "loudest_member_idx": result.loudest_member_idx,
            "mixture_path": mixture_rel,
            "member_outputs": {str(idx): {"target_dp_path": spk_dp_rel[idx]} for idx in spk_dp_rel},
        }
    )
    scene_json_path.write_text(json.dumps(scene_dict, indent=2), encoding="utf-8")
    scene_json_rel = to_relative(scene_json_path)

    spk_dicts: Dict[int, Dict] = {}
    for m in row.members:
        spk_dict = {
            "session_id": row.session_id,
            "split": row.split,
            "spk_idx": m.idx,
            "corpus": row.corpus,
            "speaker": m.speaker,
            "utt_id": m.utt_id,
            "source_audio": m.source_audio,
            "text": m.text,
            "theta_deg": m.theta_deg,
            "theta_query_deg": m.theta_query_deg,
            "r_m": m.r_m,
            "z_m": m.z_m,
            "start_s": m.start_s,
            "dur_s": m.dur_s,
            "mixture_path": mixture_rel,
            "target_dp_path": spk_dp_rel[m.idx],
            "scene_json": scene_json_rel,
            "co_speakers": _co_speakers(row, exclude_idx=m.idx),
        }
        spk_dict.update(_scene_fields(row, result.measured_snr_db))
        spk_dict["is_null"] = False
        spk_json_path = session_dir / f"spk{m.idx:02d}_dp.json"
        spk_json_path.write_text(json.dumps(spk_dict, indent=2), encoding="utf-8")
        spk_dicts[m.idx] = spk_dict

    target_indices = [row.target_member_idx] if row.target_member_idx is not None else [m.idx for m in row.members]
    rows_out = [spk_dicts[i] for i in target_indices]

    if row.null_theta_deg is not None:
        rows_out.append(_build_null_row(row, result.measured_snr_db, mixture_rel, scene_json_rel, result.session_duration_s))

    return rows_out
