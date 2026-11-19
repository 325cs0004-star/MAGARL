#!/usr/bin/env python3
"""Run matched MAGARL experiments over path-loss and shadowing conditions.

Examples:
    python scripts/run_path_loss_sweep.py --smoke
    python scripts/run_path_loss_sweep.py --exponents 2.2 3.0 3.8 \
        --shadowing 0 4 8 --train-steps 10000 --seeds 42 43 44 45 46

Every cell reuses the same episode files and derives its frozen channel
realization from the episode seed. Policies therefore face paired mobility,
failure, demand and shadowing conditions within each cell.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def tag(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--exponents", type=float, nargs="+", default=[2.2, 3.0, 3.8])
    p.add_argument("--shadowing", type=float, nargs="+", default=[0.0, 4.0, 8.0])
    p.add_argument("--train-steps", type=int, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out-root", default="results_pathloss")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    for exponent in a.exponents:
        for sigma in a.shadowing:
            cell = f"n{tag(exponent)}_sigma{tag(sigma)}"
            out = ROOT / a.out_root / cell
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "run_experiment.py"),
                "--workers", str(max(1, a.workers)),
                "--out-dir", str(out),
                "--set",
                "topology.radio_model=log_distance",
                f"topology.path_loss_exponent={exponent}",
                f"topology.shadowing_std_db={sigma}",
            ]
            if a.smoke:
                cmd.append("--smoke")
            if a.train_steps is not None:
                cmd.extend(["--train-steps", str(a.train_steps)])
            if a.seeds:
                cmd.extend(["--seeds", *[str(x) for x in a.seeds]])
            if a.models:
                cmd.extend(["--models", *a.models])
            print(" ".join(cmd), flush=True)
            if not a.dry_run:
                subprocess.run(cmd, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
