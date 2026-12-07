#!/usr/bin/env python
"""Step 3: render a prefix of ``session_plan.jsonl`` and write ``{train,dev,test}.jsonl``.

The first ``--n-train`` / ``--n-dev`` / ``--n-test`` rows of each split are rendered, in plan
order, so a larger run is always a superset of a smaller one. Test rows cycle through the grid
cells, so a prefix covers every cell about evenly. ``-1`` (or ``--all``) renders every row.

A session whose files are already complete on disk is not re-rendered; its manifest rows are
read back. Pass ``--force`` to render everything again.

Usage:
    python scripts/3_render_sessions.py --all
    python scripts/3_render_sessions.py --n-train 100 --n-dev 17 --n-test 210 --workers 0
"""
from __future__ import annotations

import os

# One BLAS thread per process, set before numpy is imported, so --workers does not
# oversubscribe cores.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm import tqdm

from synth.metadata import read_existing_manifest_rows, write_session_outputs
from synth.paths import FS, MANIFESTS_ROOT, SESSION_PLAN_PATH, ensure_output_dirs
from synth.planner import GRID_CELLS, SessionPlanRow
from synth.render import render_session

ALL_SENTINEL = -1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session-plan", type=Path, default=SESSION_PLAN_PATH)
    parser.add_argument("--n-train", type=int, default=100, help=f"{ALL_SENTINEL} = every planned train session")
    parser.add_argument("--n-dev", type=int, default=17, help=f"{ALL_SENTINEL} = every planned dev session")
    parser.add_argument("--n-test", type=int, default=210, help=f"{ALL_SENTINEL} = every planned test session")
    parser.add_argument("--all", action="store_true", help="shorthand for --n-train -1 --n-dev -1 --n-test -1")
    parser.add_argument("--out-dir", type=Path, default=MANIFESTS_ROOT, help="where to write {split}.jsonl")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel worker processes for rendering (1=sequential, 0=os.cpu_count())",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="always re-render every selected session, even if its output already looks complete on disk",
    )
    args = parser.parse_args()
    if args.all:
        args.n_train = args.n_dev = args.n_test = ALL_SENTINEL
    return args


def load_all_rows(session_plan_path: Path) -> List[SessionPlanRow]:
    rows: List[SessionPlanRow] = []
    with session_plan_path.open(encoding="utf-8") as f:
        for line in tqdm(f, desc="read session_plan.jsonl", unit="session"):
            rows.append(SessionPlanRow.from_json_dict(json.loads(line)))
    return rows


def select_rows(rows: List[SessionPlanRow], n_train: int, n_dev: int, n_test: int) -> List[SessionPlanRow]:
    """First N rows per split, in plan order (`N=-1` takes every row of that split)."""
    selected: List[SessionPlanRow] = []
    counts = defaultdict(int)
    limits = {"train": n_train, "dev": n_dev, "test": n_test}
    for row in rows:  # rows are already in plan-file order
        limit = limits.get(row.split, 0)
        if limit != ALL_SENTINEL and counts[row.split] >= limit:
            continue
        counts[row.split] += 1
        selected.append(row)
    return selected


def report_test_cell_coverage(selected: List[SessionPlanRow]) -> None:
    """Print how many selected test rows fall in each grid cell; warn about empty cells."""
    cell_counts: Dict[str, int] = defaultdict(int)
    for row in selected:
        if row.split == "test" and row.grid_cell:
            cell_counts[row.grid_cell] += 1
    if not cell_counts:
        return
    print("[step 3] test grid_cell coverage:")
    for cell in GRID_CELLS:
        label = cell["label"]
        print(f"  {label}: {cell_counts.get(label, 0)}")
    missing = [cell["label"] for cell in GRID_CELLS if cell_counts.get(cell["label"], 0) == 0]
    if missing:
        print(f"[step 3] WARNING: {len(missing)} grid cell(s) got 0 selected rows: {missing}")


def _render_one(row: SessionPlanRow, force: bool) -> Tuple[str, List[Dict], bool]:
    """Render or resume one session. Top-level so worker processes can pickle it.

    Returns `(split, manifest_rows, resumed)`."""
    if not force:
        existing = read_existing_manifest_rows(row)
        if existing is not None:
            return row.split, existing, True
    result = render_session(row, fs=FS)
    rows_for_manifest = write_session_outputs(row, result, fs=FS)
    return row.split, rows_for_manifest, False


def render_and_write(rows: List[SessionPlanRow], out_dir: Path, workers: int = 1, force: bool = False) -> Dict[str, List[Dict]]:
    results: List[Optional[Tuple[str, List[Dict], bool]]] = [None] * len(rows)
    if workers <= 1:
        for i, row in enumerate(tqdm(rows, desc="render sessions (pyroomacoustics)", unit="session")):
            results[i] = _render_one(row, force)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_render_one, row, force): i for i, row in enumerate(rows)}
            for fut in tqdm(
                as_completed(futs),
                total=len(rows),
                desc=f"render sessions (pyroomacoustics, {workers} workers)",
                unit="session",
            ):
                results[futs[fut]] = fut.result()

    manifest_rows: Dict[str, List[Dict]] = defaultdict(list)
    n_resumed = 0
    for split, rows_for_manifest, resumed in results:
        manifest_rows[split].extend(rows_for_manifest)
        n_resumed += int(resumed)
    if n_resumed:
        print(f"[step 3] resumed {n_resumed}/{len(rows)} session(s) already fully rendered on disk")
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, mrows in manifest_rows.items():
        path = out_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in mrows:
                f.write(json.dumps(r) + "\n")
        print(f"[step 3] wrote {len(mrows)} rows -> {path}")
    return manifest_rows


def main() -> None:
    args = parse_args()
    ensure_output_dirs()

    print(f"[step 3] reading {args.session_plan}")
    rows = load_all_rows(args.session_plan)
    selected = select_rows(rows, args.n_train, args.n_dev, args.n_test)
    by_split = defaultdict(int)
    for r in selected:
        by_split[r.split] += 1
    print(f"[step 3] selected {len(selected)} sessions: {dict(by_split)}")
    report_test_cell_coverage(selected)

    workers = args.workers if args.workers > 0 else (os.cpu_count() or 1)
    print(f"[step 3] rendering with {workers} worker(s){' (--force: ignoring existing output)' if args.force else ''}")
    render_and_write(selected, args.out_dir, workers=workers, force=args.force)


if __name__ == "__main__":
    main()
