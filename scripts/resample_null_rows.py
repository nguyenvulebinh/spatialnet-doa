#!/usr/bin/env python
"""Optional, after step 3: keep only a fraction of null-direction rows in train/dev.

Every session adds one null-direction row, about a quarter of train/dev rows for 2-4 speaker
sessions. This drops a random subset of them from ``{split}.jsonl``. Audio is untouched: null
rows only point at an existing mixture and the shared silence target. Other rows keep their
order. Test is left alone by default, since its null rows are part of each grid cell.

Usage:
    python scripts/resample_null_rows.py --dry-run
    python scripts/resample_null_rows.py
    python scripts/resample_null_rows.py --target-null-frac 0.1 --splits train
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import List

DEFAULT_MANIFESTS_DIR = Path(__file__).resolve().parents[1] / "data-bin" / "doa_synthetic" / "manifests"


def resample_split(path: Path, target_null_frac: float, seed: int, dry_run: bool, backup: bool) -> None:
    if not path.is_file():
        print(f"[skip] {path}: not found")
        return

    is_null_flags: List[bool] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            is_null_flags.append(bool(row.get("is_null", False)))

    total = len(is_null_flags)
    null_indices = [i for i, flag in enumerate(is_null_flags) if flag]
    n_null = len(null_indices)
    n_real = total - n_null

    if total == 0 or n_real == 0:
        print(f"[skip] {path}: no non-null rows to rebalance against (total={total}, null={n_null})")
        return

    # Solve target_null / (n_real + target_null) == target_null_frac for target_null.
    target_null = int(round(n_real * target_null_frac / (1.0 - target_null_frac)))
    print(
        f"[{path.name}] total={total} real={n_real} null={n_null} (null_frac={n_null / total:.4f})"
    )

    if target_null >= n_null:
        print(
            f"  [skip] current null_frac already <= target {target_null_frac:.4f} "
            f"(would need target_null={target_null} >= current {n_null}); leaving unchanged"
        )
        return

    rng = random.Random(seed)
    keep_null = set(rng.sample(null_indices, target_null))
    drop_count = n_null - target_null
    new_total = n_real + target_null
    print(
        f"  dropping {drop_count} of {n_null} null rows (seed={seed}) "
        f"-> new total={new_total}  new null_frac={target_null / new_total:.4f}"
    )

    if dry_run:
        print("  [dry-run] no files written")
        return

    if backup:
        backup_path = path.with_suffix(path.suffix + ".bak")
        if backup_path.exists():
            print(f"  backup already exists, not overwriting: {backup_path}")
        else:
            shutil.copy2(path, backup_path)
            print(f"  backed up original -> {backup_path}")

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    written = 0
    with path.open("r", encoding="utf-8") as fin, tmp_path.open("w", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            if is_null_flags[i] and i not in keep_null:
                continue
            fout.write(line)
            written += 1
    tmp_path.replace(path)  # atomic on the same filesystem -- safe even if something else has `path` open
    assert written == new_total, f"expected to write {new_total} rows, wrote {written}"
    print(f"  wrote {written} rows -> {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifests-dir", type=Path, default=DEFAULT_MANIFESTS_DIR)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "dev"],
        help="which {split}.jsonl files to rebalance (test is excluded by default -- "
        "its null row is part of the controlled eval-grid design, not something to rebalance)",
    )
    parser.add_argument("--target-null-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1234, help="RNG seed for which null rows to keep")
    parser.add_argument("--dry-run", action="store_true", help="only print what would change, write nothing")
    parser.add_argument(
        "--no-backup",
        dest="backup",
        action="store_false",
        help="skip writing a {split}.jsonl.bak copy of the original before rewriting",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for split in args.splits:
        resample_split(
            args.manifests_dir / f"{split}.jsonl",
            target_null_frac=args.target_null_frac,
            seed=args.seed,
            dry_run=args.dry_run,
            backup=args.backup,
        )


if __name__ == "__main__":
    main()
