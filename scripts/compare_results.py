#!/usr/bin/env python3
"""Compare two result folders cell by cell, ignoring wall-clock columns (v4, 19 Nov 2026).

Used for the identical-results check of the map recorder: one run with map recording and one with
--no-plots must give identical per_seed_results.csv, summary.csv, significance_vs_proposed.csv and
timeseries.csv.

    .venv/bin/python scripts/compare_results.py results_with_maps results_no_plots
"""
from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

FILES = ("per_seed_results.csv", "summary.csv", "significance_vs_proposed.csv", "timeseries.csv")


def load(path: Path):
    rows = list(csv.DictReader(open(path, newline="")))
    keep = [k for k in (rows[0] if rows else []) if "wall_seconds" not in k]
    return keep, "\n".join(",".join(r[k] for k in keep) for r in rows)


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__); return 2
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    bad = 0
    for f in FILES:
        if not (a / f).is_file() or not (b / f).is_file():
            print(f"{f}: missing in one folder"); bad += 1; continue
        (ka, ta), (kb, tb) = load(a / f), load(b / f)
        same = ka == kb and ta == tb
        bad += not same
        print(f"{f}: {'IDENTICAL' if same else 'DIFFERENT'}  {hashlib.sha256(ta.encode()).hexdigest()[:16]}  "
              f"{hashlib.sha256(tb.encode()).hexdigest()[:16]}  ({len(ka)} columns, wall-clock dropped)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
