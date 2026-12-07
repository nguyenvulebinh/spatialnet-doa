"""Step 2: turn utterance pools into fully specified sessions.

No audio is read or written here. Every random choice for a session is made here and stored
on its ``SessionPlanRow``: room, array placement, speaker angles and timing, RT60 and SNR,
noise clips, microphone imperfections, source level, and the null-direction query.
``synth.render.render_session`` is then a pure function of one row.

Train and dev use free sessions (2-4 speakers at random angles). Test uses a fixed grid of
angular separations and interferer counts.
"""
from __future__ import annotations

import json
import zlib
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np
from tqdm import tqdm

from synth.corpus import Utterance
from synth.room_noise import pick_diffuse_clip_paths, pick_point_clip

# --- Room and speakers ---
ROOM_LW_RANGE = (4.0, 7.5)
ROOM_H_RANGE = (2.6, 3.4)
MIC_Z_RANGE = (1.0, 1.3)
MEMBER_R_RANGE = (0.6, 2.2)  # speaker distance from the array centre, meters
MEMBER_Z_RANGE = (1.15, 1.65)
RT60_RANGE = (0.2, 0.9)
SNR_RANGE = (3.0, 30.0)

MIN_SESSION_N = 2
MAX_SESSION_N = 4

# --- Array placement and per-microphone imperfection ---
MIC_WALL_CLEARANCE_M = 0.8  # min distance from the array centre to a wall
PLACEMENT_WALL_MARGIN_M = 0.15  # extra margin kept between any source and a wall
MIC_POSITION_JITTER_STD_M = 0.0015
MIC_POSITION_JITTER_MAX_M = 0.003
MIC_GAIN_STD_DB = 1.0
MIC_GAIN_MAX_DB = 3.0
MIC_DELAY_STD_SAMPLES = 0.15
MIC_DELAY_MAX_SAMPLES = 0.5
MIC_TILT_STD = 0.06
MIC_TILT_MAX = 0.15
TABLE_REFLECTION_PROB = 0.7  # some sessions have no hard table under the array
TABLE_DEVICE_HEIGHT_RANGE_M = (0.03, 0.09)
TABLE_REFLECTION_GAIN_RANGE = (0.15, 0.4)

# --- Source level ---
DEFAULT_SOURCE_LEVEL_DBFS = -23.0  # dataclass default only; every planned row draws a level
SOURCE_LEVEL_DBFS_RANGE = (-36.0, -30.0)
RESAMPLE_ROUNDTRIP_PROB = 0.3

# --- Directional noise sources ---
N_POINT_NOISE_RANGE = (0, 2)  # inclusive
POINT_NOISE_R_RANGE = (1.0, 3.0)
POINT_NOISE_Z_RANGE = (0.5, 2.0)
# Relative to the loudest speaker's direct path. Kept below 0 dB so a distractor never ends up
# louder than the speaker it is meant to distract from.
POINT_NOISE_LEVEL_DB_RANGE = (-15.0, -3.0)
POINT_NOISE_CLIP_POOL_S = 60.0  # window for the random start offset inside a clip

# --- Null-direction rows and angle labels ---
NULL_MIN_MARGIN_DEG = 35.0  # a null query is at least this far from every speaker
THETA_LABEL_JITTER_STD_DEG = 3.0
THETA_LABEL_JITTER_MAX_DEG = 10.0  # about the angle error of a real DOA estimate
# Directions a small symmetric array confuses most easily. With some probability one speaker
# is placed exactly there relative to another.
ALIAS_HARD_NEGATIVE_PROB = 0.3
ALIAS_HARD_NEGATIVE_OFFSETS_DEG = [90.0, -90.0, 180.0]

# --- Test grid ---
# Primary cells: angular separation x number of interferers, at nominal RT60/SIR/SNR.
# Extra cells sweep RT60, SIR, and SNR one at a time at dtheta=90, K=2.
PRIMARY_DELTA_THETAS = [15.0, 30.0, 60.0, 90.0, 135.0]
PRIMARY_KS = [1, 2, 3]
NOMINAL_RT60_S = 0.4
NOMINAL_SIR_DB = 0.0
NOMINAL_SNR_DB = 15.0
BONUS_DELTA_THETA = 90.0
BONUS_K = 2
BONUS_RT60_VALUES = [0.2, 0.6]  # 0.4 is already a primary cell
BONUS_SIR_VALUES = [-5.0, 5.0]  # 0 is already a primary cell
BONUS_SNR_VALUES = [5.0, 25.0]  # 15 is already a primary cell


@dataclass
class SessionMember:
    idx: int
    speaker: str
    utt_id: str
    source_audio: str
    text: str
    dur_s: float
    theta_deg: float  # true render angle in the array frame
    # Angle given to the model. Jittered for train/dev to match a real DOA estimate; equal to
    # theta_deg on the test grid so evaluation is exact.
    theta_query_deg: float
    r_m: float
    z_m: float
    start_s: float


@dataclass
class SessionPlanRow:
    session_id: str
    split: str
    corpus: str
    seed: int
    room: List[float]
    mic_center: List[float]
    array_yaw_deg: float
    mics_m: List[List[float]]
    geo_source: str
    rt60_s: float
    snr_db: float
    noise_seed: int
    members: List[SessionMember] = field(default_factory=list)
    sir_db: Optional[float] = None
    grid_cell: Optional[str] = None
    target_member_idx: Optional[int] = None

    # --- noise ---
    diffuse_clip_paths: List[str] = field(default_factory=list)
    diffuse_offsets_s: List[float] = field(default_factory=list)
    device_floor_offset_s: float = 0.0
    device_floor_rotation: int = 0
    device_floor_mirror: bool = False
    point_noises: List[Dict] = field(default_factory=list)

    # --- room acoustics ---
    use_ray_tracing: bool = True

    # --- array placement and imperfection ---
    table_gain: float = 0.0
    table_z_offset_m: float = 0.0
    mic_gain_db: List[float] = field(default_factory=list)
    mic_delay_samples: List[float] = field(default_factory=list)
    mic_tilt: List[float] = field(default_factory=list)

    # --- level ---
    source_level_dbfs: float = DEFAULT_SOURCE_LEVEL_DBFS
    resample_roundtrip: bool = False

    # --- null-direction row ---
    null_theta_deg: Optional[float] = None

    # Broadband rolloff shared by every microphone. Plans written before this field existed
    # keep the XVF3800 value. A geometry file that does not set ``common_tilt`` stores 0.
    common_tilt: float = -0.45

    def to_json_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_json_dict(d: Dict) -> "SessionPlanRow":
        members = [SessionMember(**m) for m in d["members"]]
        kwargs = {k: v for k, v in d.items() if k != "members"}
        return SessionPlanRow(members=members, **kwargs)


def load_geo(path: Path) -> Dict:
    """Read a geometry file. ``mics_m`` length is the mixture channel count.

    ``name`` labels the array in session metadata. ``common_tilt`` is optional; missing means
    no shared rolloff.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing microphone geometry: {path}")
    geo = json.loads(path.read_text(encoding="utf-8"))
    if not geo.get("mics_m"):
        raise ValueError(f"{path}: mics_m must list at least one microphone")
    geo.setdefault("name", path.stem)
    geo.setdefault("common_tilt", 0.0)
    return geo


def pool_seed(master_seed: int, split: str, corpus: str) -> int:
    """Deterministically derive one RNG seed per (split, corpus) pool from the master seed."""
    tag = zlib.crc32(f"{split}:{corpus}".encode("utf-8"))
    seq = np.random.SeedSequence([int(master_seed) & 0xFFFFFFFF, int(tag)])
    return int(seq.generate_state(1)[0])


def _pop_disjoint_group(queue: "deque[Utterance]", n_target: int) -> Optional[List[Utterance]]:
    """Pop `n_target` utterances from different speakers off the front of `queue`.

    A clip whose speaker is already picked goes to the back. Returns None, with `queue`
    restored, when the pool runs out before `n_target` speakers are found; the caller drops
    the remainder.
    """
    picks: List[Utterance] = []
    used_ids = set()
    deferred: List[Utterance] = []
    while len(picks) < n_target:
        if not queue:
            queue.extend(deferred)
            queue.extendleft(reversed(picks))
            return None
        cand = queue.popleft()
        if cand.speaker in used_ids:
            deferred.append(cand)
        else:
            picks.append(cand)
            used_ids.add(cand.speaker)
    queue.extend(deferred)
    return picks


def _assign_start_times(utts: List[Utterance], rng: np.random.Generator) -> List[float]:
    """The longest utterance starts at 0. Every other one starts at a random offset that keeps
    it inside the longest one."""
    durations = [u.dur_s for u in utts]
    anchor_idx = int(np.argmax(durations))
    session_duration = durations[anchor_idx]
    starts = [0.0] * len(utts)
    for i, dur in enumerate(durations):
        if i == anchor_idx:
            continue
        span = max(session_duration - dur, 0.0)
        starts[i] = float(rng.uniform(0.0, span)) if span > 0 else 0.0
    return starts


def _jitter_mic_positions(mics_m: List[List[float]], rng: np.random.Generator) -> List[List[float]]:
    """1-3 mm position error per microphone. Angle labels stay in the nominal array frame."""
    out = []
    for m in mics_m:
        jitter = np.clip(rng.normal(0.0, MIC_POSITION_JITTER_STD_M, size=3), -MIC_POSITION_JITTER_MAX_M, MIC_POSITION_JITTER_MAX_M)
        out.append([float(c) + float(j) for c, j in zip(m, jitter)])
    return out


def _draw_mic_imperfections(n_mics: int, rng: np.random.Generator) -> (List[float], List[float], List[float]):
    """Per-microphone gain, delay, and tilt relative to mic 0, which stays the reference."""
    gains = np.clip(rng.normal(0.0, MIC_GAIN_STD_DB, size=n_mics), -MIC_GAIN_MAX_DB, MIC_GAIN_MAX_DB)
    delays = np.clip(rng.normal(0.0, MIC_DELAY_STD_SAMPLES, size=n_mics), -MIC_DELAY_MAX_SAMPLES, MIC_DELAY_MAX_SAMPLES)
    tilts = np.clip(rng.normal(0.0, MIC_TILT_STD, size=n_mics), -MIC_TILT_MAX, MIC_TILT_MAX)
    gains[0], delays[0], tilts[0] = 0.0, 0.0, 0.0
    return gains.tolist(), delays.tolist(), tilts.tolist()


def _draw_table_reflection(rng: np.random.Generator) -> (float, float):
    if rng.uniform() >= TABLE_REFLECTION_PROB:
        return 0.0, 0.0
    gain = float(rng.uniform(*TABLE_REFLECTION_GAIN_RANGE))
    z_offset = float(rng.uniform(*TABLE_DEVICE_HEIGHT_RANGE_M))
    return gain, z_offset


def _max_safe_radius(mic_center: List[float], room: List[float], margin: float = PLACEMENT_WALL_MARGIN_M) -> float:
    """Largest radius around `mic_center` that stays inside `room` in every direction."""
    return max(0.3, min(mic_center[0], room[0] - mic_center[0], mic_center[1], room[1] - mic_center[1]) - margin)


def _resolve_room_and_array(rng: np.random.Generator, geo: Dict):
    room = [
        float(rng.uniform(*ROOM_LW_RANGE)),
        float(rng.uniform(*ROOM_LW_RANGE)),
        float(rng.uniform(*ROOM_H_RANGE)),
    ]
    mic_z = float(rng.uniform(*MIC_Z_RANGE))
    yaw_deg = float(rng.uniform(0.0, 360.0))
    # Place the array anywhere with wall clearance, not only at the room centre.
    cx = float(rng.uniform(MIC_WALL_CLEARANCE_M, room[0] - MIC_WALL_CLEARANCE_M))
    cy = float(rng.uniform(MIC_WALL_CLEARANCE_M, room[1] - MIC_WALL_CLEARANCE_M))
    mic_center = [cx, cy, mic_z]
    mics_local = _jitter_mic_positions(geo["mics_m"], rng)
    return room, mic_center, yaw_deg, mics_local


def _pick_null_theta(member_thetas: List[float], rng: np.random.Generator) -> float:
    """A query direction at least `NULL_MIN_MARGIN_DEG` from every speaker. The target for
    that row is silence."""
    candidates = np.arange(0.0, 360.0, 1.0)
    thetas = np.asarray(member_thetas)
    dists = np.array([float(np.min(np.abs((thetas - c + 180.0) % 360.0 - 180.0))) if len(thetas) else 180.0 for c in candidates])
    eligible = candidates[dists >= NULL_MIN_MARGIN_DEG]
    if len(eligible) == 0:
        return float(candidates[int(np.argmax(dists))])
    return float(rng.choice(eligible))


def _jitter_theta_query(theta_true_deg: float, rng: np.random.Generator) -> float:
    jitter = float(np.clip(rng.normal(0.0, THETA_LABEL_JITTER_STD_DEG), -THETA_LABEL_JITTER_MAX_DEG, THETA_LABEL_JITTER_MAX_DEG))
    return (theta_true_deg + jitter) % 360.0


def _draw_point_noises(rng: np.random.Generator, split: str, max_r: float) -> List[Dict]:
    """0-2 directional noise sources. The clip pool is non-speech, so they may sit at any angle."""
    n = int(rng.integers(N_POINT_NOISE_RANGE[0], N_POINT_NOISE_RANGE[1] + 1))
    picks = []
    for _ in range(n):
        clip = pick_point_clip(rng, split)
        r_m = min(float(rng.uniform(*POINT_NOISE_R_RANGE)), max_r)
        picks.append(
            {
                "clip_id": clip["clip_id"],
                "clip_path": clip["path"],
                "theta_deg": float(rng.uniform(0.0, 360.0)),
                "r_m": r_m,
                "z_m": float(rng.uniform(*POINT_NOISE_Z_RANGE)),
                "level_db": float(rng.uniform(*POINT_NOISE_LEVEL_DB_RANGE)),
                "offset_s": float(rng.uniform(0.0, POINT_NOISE_CLIP_POOL_S)),
            }
        )
    return picks


def _draw_noise_plan(rng: np.random.Generator, split: str, n_mics: int, max_r: float) -> Dict:
    diffuse_clip_paths = pick_diffuse_clip_paths(rng, split, n_mics)
    diffuse_offsets_s = [float(rng.uniform(0.0, 60.0)) for _ in range(n_mics)]
    return {
        "diffuse_clip_paths": diffuse_clip_paths,
        "diffuse_offsets_s": diffuse_offsets_s,
        "device_floor_offset_s": float(rng.uniform(0.0, 1000.0)),
        "device_floor_rotation": int(rng.integers(0, n_mics)),
        "device_floor_mirror": bool(rng.uniform() < 0.5),
        "point_noises": _draw_point_noises(rng, split, max_r),
    }


def _member(i: int, u: Utterance, theta: float, theta_query: float, r_z: tuple, start_s: float) -> SessionMember:
    return SessionMember(
        idx=i,
        speaker=u.speaker,
        utt_id=u.utt_id,
        source_audio=u.source_audio,
        text=u.text,
        dur_s=u.dur_s,
        theta_deg=theta,
        theta_query_deg=theta_query,
        r_m=r_z[0],
        z_m=r_z[1],
        start_s=start_s,
    )


def _make_members(picks: List[Utterance], thetas: List[float], rng: np.random.Generator, jitter_query: bool, max_r: float) -> List[SessionMember]:
    r_z = [(min(float(rng.uniform(*MEMBER_R_RANGE)), max_r), float(rng.uniform(*MEMBER_Z_RANGE))) for _ in picks]
    starts = _assign_start_times(picks, rng)
    return [
        _member(i, u, thetas[i], _jitter_theta_query(thetas[i], rng) if jitter_query else thetas[i], r_z[i], starts[i])
        for i, u in enumerate(picks)
    ]


def plan_free_sessions(
    utts: List[Utterance],
    split: str,
    corpus: str,
    master_seed: int,
    geo_path: Path,
) -> Iterator[SessionPlanRow]:
    """Shuffle once and group into 2-4 speaker sessions until the pool is used up."""
    geo = load_geo(geo_path)
    base_seed = pool_seed(master_seed, split, corpus)
    rng = np.random.default_rng(base_seed)
    order = rng.permutation(len(utts))
    queue: "deque[Utterance]" = deque(utts[i] for i in order)

    idx = 0
    with tqdm(total=len(queue), desc=f"plan_free[{split}/{corpus}]", unit="utt") as pbar:
        while len(queue) >= MIN_SESSION_N:
            n_target = int(rng.integers(MIN_SESSION_N, MAX_SESSION_N + 1))
            picks = _pop_disjoint_group(queue, n_target)
            if picks is None:
                break  # remainder dropped
            pbar.update(len(picks))

            room, mic_center, yaw_deg, mics_local = _resolve_room_and_array(rng, geo)
            max_r = _max_safe_radius(mic_center, room)
            # Draw order is fixed so a seed always reproduces the same plan:
            # room -> array -> per-speaker (theta, r, z) -> confusable-angle override -> label
            # jitter -> RT60 -> SNR -> noise seed -> noise, table, microphone, level -> start
            # times -> null query.
            thetas: List[float] = []
            r_z: List[tuple] = []
            for _ in picks:
                thetas.append(float(rng.uniform(0.0, 360.0)))
                r_z.append((min(float(rng.uniform(*MEMBER_R_RANGE)), max_r), float(rng.uniform(*MEMBER_Z_RANGE))))

            if len(picks) >= 2 and rng.uniform() < ALIAS_HARD_NEGATIVE_PROB:
                offset = float(rng.choice(ALIAS_HARD_NEGATIVE_OFFSETS_DEG))
                thetas[-1] = (thetas[0] + offset) % 360.0

            theta_query = [_jitter_theta_query(th, rng) for th in thetas]

            rt60_s = float(rng.uniform(*RT60_RANGE))
            snr_db = float(rng.uniform(*SNR_RANGE))
            noise_seed = int(rng.integers(0, 2**31 - 1))
            noise_plan = _draw_noise_plan(rng, split, len(mics_local), max_r)
            table_gain, table_z_offset_m = _draw_table_reflection(rng)
            mic_gain_db, mic_delay_samples, mic_tilt = _draw_mic_imperfections(len(mics_local), rng)
            source_level_dbfs = float(rng.uniform(*SOURCE_LEVEL_DBFS_RANGE))
            resample_roundtrip = bool(rng.uniform() < RESAMPLE_ROUNDTRIP_PROB)
            starts = _assign_start_times(picks, rng)
            null_theta_deg = _pick_null_theta(thetas, rng)

            members = [_member(i, u, thetas[i], theta_query[i], r_z[i], starts[i]) for i, u in enumerate(picks)]

            yield SessionPlanRow(
                session_id=f"{corpus}_{split}_{idx:06d}",
                split=split,
                corpus=corpus,
                seed=base_seed + idx,
                room=room,
                mic_center=mic_center,
                array_yaw_deg=yaw_deg,
                mics_m=mics_local,
                geo_source=geo["name"],
                common_tilt=float(geo["common_tilt"]),
                rt60_s=rt60_s,
                snr_db=snr_db,
                noise_seed=noise_seed,
                members=members,
                table_gain=table_gain,
                table_z_offset_m=table_z_offset_m,
                mic_gain_db=mic_gain_db,
                mic_delay_samples=mic_delay_samples,
                mic_tilt=mic_tilt,
                source_level_dbfs=source_level_dbfs,
                resample_roundtrip=resample_roundtrip,
                null_theta_deg=null_theta_deg,
                **noise_plan,
            )
            idx += 1


def _build_grid_cells() -> List[Dict]:
    cells: List[Dict] = []
    for dtheta in PRIMARY_DELTA_THETAS:
        for k in PRIMARY_KS:
            cells.append(
                {
                    "label": f"dtheta={dtheta:g}_k={k}",
                    "delta_theta": dtheta,
                    "k": k,
                    "rt60_s": NOMINAL_RT60_S,
                    "sir_db": NOMINAL_SIR_DB,
                    "snr_db": NOMINAL_SNR_DB,
                }
            )
    for rt60 in BONUS_RT60_VALUES:
        cells.append(
            {
                "label": f"dtheta={BONUS_DELTA_THETA:g}_k={BONUS_K}_rt60={rt60:g}",
                "delta_theta": BONUS_DELTA_THETA,
                "k": BONUS_K,
                "rt60_s": rt60,
                "sir_db": NOMINAL_SIR_DB,
                "snr_db": NOMINAL_SNR_DB,
            }
        )
    for sir in BONUS_SIR_VALUES:
        cells.append(
            {
                "label": f"dtheta={BONUS_DELTA_THETA:g}_k={BONUS_K}_sir={sir:g}",
                "delta_theta": BONUS_DELTA_THETA,
                "k": BONUS_K,
                "rt60_s": NOMINAL_RT60_S,
                "sir_db": sir,
                "snr_db": NOMINAL_SNR_DB,
            }
        )
    for snr in BONUS_SNR_VALUES:
        cells.append(
            {
                "label": f"dtheta={BONUS_DELTA_THETA:g}_k={BONUS_K}_snr={snr:g}",
                "delta_theta": BONUS_DELTA_THETA,
                "k": BONUS_K,
                "rt60_s": NOMINAL_RT60_S,
                "sir_db": NOMINAL_SIR_DB,
                "snr_db": snr,
            }
        )
    return cells


GRID_CELLS = _build_grid_cells()


def plan_grid_sessions(
    utts: List[Utterance],
    split: str,
    corpus: str,
    master_seed: int,
    geo_path: Path,
) -> Iterator[SessionPlanRow]:
    """Cycle through the test grid, taking ``1 + K`` speakers per cell until the pool runs out.

    The first speaker is the target. Angles are exact (no label jitter, no confusable-angle
    override) so each cell measures one angular separation. Every session also gets a
    null-direction row.
    """
    geo = load_geo(geo_path)
    base_seed = pool_seed(master_seed, split, corpus)
    rng = np.random.default_rng(base_seed)
    order = rng.permutation(len(utts))
    queue: "deque[Utterance]" = deque(utts[i] for i in order)
    cells = GRID_CELLS

    idx = 0
    cell_i = 0
    with tqdm(total=len(queue), desc=f"plan_grid[{split}/{corpus}]", unit="utt") as pbar:
        while True:
            cell = cells[cell_i % len(cells)]
            n_target = 1 + cell["k"]
            picks = _pop_disjoint_group(queue, n_target)
            if picks is None:
                break  # remainder dropped
            pbar.update(len(picks))

            room, mic_center, yaw_deg, mics_local = _resolve_room_and_array(rng, geo)
            max_r = _max_safe_radius(mic_center, room)
            target_theta = float(rng.uniform(0.0, 360.0))
            thetas = [target_theta]
            for _ in range(cell["k"]):
                sign = 1.0 if rng.uniform() < 0.5 else -1.0
                thetas.append((target_theta + sign * cell["delta_theta"]) % 360.0)

            members = _make_members(picks, thetas, rng, jitter_query=False, max_r=max_r)
            noise_seed = int(rng.integers(0, 2**31 - 1))
            noise_plan = _draw_noise_plan(rng, split, len(mics_local), max_r)
            table_gain, table_z_offset_m = _draw_table_reflection(rng)
            mic_gain_db, mic_delay_samples, mic_tilt = _draw_mic_imperfections(len(mics_local), rng)
            source_level_dbfs = float(rng.uniform(*SOURCE_LEVEL_DBFS_RANGE))
            resample_roundtrip = bool(rng.uniform() < RESAMPLE_ROUNDTRIP_PROB)
            null_theta_deg = _pick_null_theta(thetas, rng)

            yield SessionPlanRow(
                session_id=f"{corpus}_{split}_{idx:06d}",
                split=split,
                corpus=corpus,
                seed=base_seed + idx,
                room=room,
                mic_center=mic_center,
                array_yaw_deg=yaw_deg,
                mics_m=mics_local,
                geo_source=geo["name"],
                common_tilt=float(geo["common_tilt"]),
                rt60_s=cell["rt60_s"],
                snr_db=cell["snr_db"],
                noise_seed=noise_seed,
                members=members,
                sir_db=cell["sir_db"],
                grid_cell=cell["label"],
                target_member_idx=0,
                table_gain=table_gain,
                table_z_offset_m=table_z_offset_m,
                mic_gain_db=mic_gain_db,
                mic_delay_samples=mic_delay_samples,
                mic_tilt=mic_tilt,
                source_level_dbfs=source_level_dbfs,
                resample_roundtrip=resample_roundtrip,
                null_theta_deg=null_theta_deg,
                **noise_plan,
            )
            idx += 1
            cell_i += 1
