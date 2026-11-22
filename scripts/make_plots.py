#!/usr/bin/env python3
"""Redraw the map plots and result figures of a finished run from its saved files (v4, 19 Nov 2026; L61).

A run draws them itself (experiment.map_plots, default true). This script lets a reviewer, or a machine
without matplotlib at run time, redraw them later from <results_dir>/summary.csv, timeseries.csv and
map_data/*.npz. It reads files only and writes into <results_dir>/maps/ and <results_dir>/figures/; no
result file is touched.

    .venv/bin/python scripts/make_plots.py results
    .venv/bin/python scripts/make_plots.py results --only figures

Exit code: 0 all drawn, 3 some drawn and some skipped, 1 nothing drawn, 2 not a result folder.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.mapplots import plot_all   # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_dir", help="a result folder (summary.csv, timeseries.csv, map_data/)")
    p.add_argument("--only", choices=["maps", "figures"], default=None, help="draw one kind only")
    a = p.parse_args()
    res = Path(a.results_dir)
    if not res.is_dir():
        print(f"not a folder: {res}")
        return 2
    out = plot_all(res, maps=a.only != "figures", figures=a.only != "maps")
    n = len(out["maps"]) + len(out["figures"])
    print(f"{n} files written under {res}/")
    if out["skipped"]:
        print(f"{len(out['skipped'])} map type(s) or figure(s) skipped (see the lines above)")
    return 1 if n == 0 else (3 if out["skipped"] else 0)


if __name__ == "__main__":
    sys.exit(main())
