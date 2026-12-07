#!/usr/bin/env python
"""Step 2: plan every session for one seed and write ``session_plan.jsonl``.

Needs step 1: each session stores the noise-clip paths it will use. Planning is exhaustive
for the corpus; step 3 chooses how many sessions to render. No audio is written here.

Defaults are the bundled speech manifest and the 66 mm square. Pass ``--corpus`` for another
JSONL manifest or ``lrs`` for the LRS2/LRS3 adapter, and ``--geo`` for another array.

Usage:
    python scripts/2_plan_sessions.py --seed 1234
    python scripts/2_plan_sessions.py --corpus lrs --geo path/to/array.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm import tqdm

from synth.corpus import Utterance, load_manifest
from synth.lrs import SPLIT_POOLS, load_corpus_pool
from synth.paths import SAMPLE_GEO, SAMPLE_MANIFEST, SESSION_PLAN_PATH, ensure_output_dirs
from synth.planner import (
    MAX_SESSION_N,
    PRIMARY_KS,
    SessionPlanRow,
    plan_free_sessions,
    plan_grid_sessions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=1234, help="master seed for the whole plan")
    parser.add_argument("--out", type=Path, default=SESSION_PLAN_PATH, help="output session_plan.jsonl path")
    parser.add_argument(
        "--corpus",
        type=str,
        default=str(SAMPLE_MANIFEST),
        help="JSONL speech manifest, or the literal 'lrs' for data-bin/lrs2 and data-bin/lrs3",
    )
    parser.add_argument("--geo", type=Path, default=SAMPLE_GEO, help="microphone geometry JSON")
    return parser.parse_args()


def _pools(corpus: str) -> List[Tuple[str, str, List[Utterance]]]:
    if corpus == "lrs":
        pools = []
        for split in ("train", "dev", "test"):
            for name, _csv_path in SPLIT_POOLS[split]:
                pools.append((split, name, load_corpus_pool(split, name)))
        return pools
    grouped = load_manifest(Path(corpus))
    return [(split, name, utts) for (split, name), utts in grouped.items()]


def plan_all_sessions(seed: int, corpus: str, geo: Path) -> Tuple[List[SessionPlanRow], Dict[Tuple[str, str], int]]:
    rows: List[SessionPlanRow] = []
    pool_sizes: Dict[Tuple[str, str], int] = {}
    for split, name, utts in _pools(corpus):
        pool_sizes[(split, name)] = len(utts)
        gen = (
            plan_grid_sessions(utts, split, name, seed, geo_path=geo)
            if split == "test"
            else plan_free_sessions(utts, split, name, seed, geo_path=geo)
        )
        rows.extend(gen)
    return rows, pool_sizes


def write_session_plan(rows: List[SessionPlanRow], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in tqdm(rows, desc="write session_plan.jsonl", unit="session"):
            handle.write(json.dumps(row.to_json_dict()) + "\n")


def run_plan_qa(rows: List[SessionPlanRow], pool_sizes: Dict[Tuple[str, str], int]) -> bool:
    """Return True when every hard check passed."""
    ok = True
    used_by_pool: Dict[Tuple[str, str], set] = defaultdict(set)
    size_hist: Counter = Counter()
    grid_cell_hist: Counter = Counter()

    for row in tqdm(rows, desc="plan QA: disjointness + usage", unit="session"):
        speakers = [m.speaker for m in row.members]
        if len(set(speakers)) != len(speakers):
            print(f"[QA][FAIL] session {row.session_id}: duplicate speaker among members")
            ok = False

        key = (row.split, row.corpus)
        for member in row.members:
            uid = (member.speaker, member.utt_id)
            if uid in used_by_pool[key]:
                print(f"[QA][FAIL] utterance {uid} used in more than one {key} session")
                ok = False
            used_by_pool[key].add(uid)

        size_hist[(row.split, len(row.members))] += 1
        if row.grid_cell:
            grid_cell_hist[row.grid_cell] += 1

    print("\n[QA] pool usage:")
    max_grid_n = 1 + max(PRIMARY_KS)
    for (split, corpus), n_pool in sorted(pool_sizes.items()):
        n_used = len(used_by_pool.get((split, corpus), ()))
        dropped = n_pool - n_used
        max_expected_drop = max_grid_n - 1 if split == "test" else MAX_SESSION_N - 1
        status = "OK" if 0 <= dropped <= max_expected_drop else "WARN"
        print(f"  [{status}] {split}/{corpus}: pool={n_pool} used={n_used} dropped={dropped} (max expected={max_expected_drop})")
        if status == "WARN":
            ok = False

    print("\n[QA] no test-split speaker id leaks into train/dev:")
    for corpus in {name for (_split, name) in pool_sizes}:
        test_ids = {speaker for (speaker, _utt) in used_by_pool.get(("test", corpus), ())}
        if not test_ids:
            continue
        for split in ("train", "dev"):
            pool_ids = {speaker for (speaker, _utt) in used_by_pool.get((split, corpus), ())}
            leaked = pool_ids & test_ids
            status = "OK" if not leaked else "FAIL"
            print(f"  [{status}] {split}/{corpus} vs test/{corpus}: {len(leaked)} leaked speaker ids")
            if leaked:
                ok = False

    print("\n[QA] session-size distribution (split, N) -> count:")
    for key in sorted(size_hist):
        print(f"  {key}: {size_hist[key]}")

    if grid_cell_hist:
        print("\n[QA] grid cell rep counts:")
        for key in sorted(grid_cell_hist):
            print(f"  {key}: {grid_cell_hist[key]}")

    print("\n[QA] speech file existence:")
    missing = 0
    total_members = sum(len(row.members) for row in rows)
    with tqdm(total=total_members, desc="plan QA: file existence", unit="utt") as progress:
        for row in rows:
            for member in row.members:
                if not Path(member.source_audio).is_file():
                    missing += 1
                    if missing <= 20:
                        print(f"  [QA][FAIL] missing audio for {row.session_id} member {member.idx}: {member.source_audio}")
                progress.update(1)
    status = "OK" if missing == 0 else "FAIL"
    print(f"  [{status}] {missing}/{total_members} members reference a missing wav")
    if missing:
        ok = False
    return ok


def main() -> None:
    args = parse_args()
    ensure_output_dirs()

    print(f"[step 2] seed={args.seed} corpus={args.corpus} geo={args.geo} out={args.out}")
    rows, pool_sizes = plan_all_sessions(args.seed, args.corpus, args.geo)
    print(f"[step 2] planned {len(rows)} sessions total")

    write_session_plan(rows, args.out)

    ok = run_plan_qa(rows, pool_sizes)
    print(f"\n[step 2] QA {'PASSED' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
