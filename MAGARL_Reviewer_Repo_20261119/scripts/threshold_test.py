#!/usr/bin/env python3
"""Stress sweep: find where each model breaks.

    python scripts/threshold_test.py --axis failure
    python scripts/threshold_test.py --axis mobility --seeds 42 43 44
    python scripts/threshold_test.py --axis size --levels 40 60 90

Each model is **trained once under nominal conditions**, then evaluated on test
sets regenerated at increasing stress. That is the deployment question: a model
is tuned in normal conditions and then has to survive a bad day. Retraining at
every level would answer a different and less useful question.

Two statistics are reported, both relative to each model's *own* nominal score,
so a model that starts low and degrades slowly can out-survive one that starts
high and collapses:

  retained   reward at maximum stress / nominal reward. The headline number:
             it measures graceful degradation and keeps discriminating even when
             the first stressed level is already a cliff.
  threshold  highest level still retaining `--retain` of nominal (default 70%),
             linearly interpolated. Saturates when degradation is steep, so read
             it together with `retained` and the absolute curve.

Axes
----
failure   node_failure_prob        how much of the network can die
mobility  max_speed_mps            how fast the topology churns
load      high-traffic fraction    how heavy the demand mix is
size      num_nodes                how far the policy transfers off its training size
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import describe_device, load_config, parse_override, resolve_device, set_by_path  # noqa: E402
from data.episodes import EpisodeBuilder, load_split                                          # noqa: E402
from evaluation.progress import Progress                                                      # noqa: E402
from evaluation.registry import PROPOSED_NAME, all_specs                                      # noqa: E402
from evaluation.runner import (_heuristic_for, evaluate, make_agent, make_env,             # noqa: E402
                               training_reward)

AXES: Dict[str, Dict[str, Any]] = {
    "failure":  {"key": "failure.node_failure_prob", "levels": [0.0, 0.01, 0.02, 0.04, 0.08, 0.15], "fmt": ".3f"},
    "mobility": {"key": "network.max_speed_mps",     "levels": [2, 5, 10, 20, 35, 50],        "fmt": ".0f"},
    "load":     {"key": "__load__",                  "levels": [0.10, 0.25, 0.45, 0.65, 0.85], "fmt": ".2f"},
    "size":     {"key": "__size__",                  "levels": [40, 60, 90, 120],              "fmt": ".0f"},
}


def stressed_test_set(cfg, axis: str, level: float, n_episodes: int, seed: int):
    """Regenerate the test split at one stress level.

    Failures and mobility are baked into the episode record, so a stress level is
    a *different dataset*, not a runtime flag. Regenerating keeps every model
    facing the identical stressed episodes.
    """
    local = cfg.deepcopy()
    spec = AXES[axis]
    if axis == "load":
        # shift the traffic mix toward heavy demand
        hi = float(level)
        rest = (1.0 - hi) / 2.0
        local["service"]["traffic_mix"] = {"low": rest, "medium": rest, "high": hi}
    elif axis == "size":
        local["data"]["node_sizes"] = [int(level)]
    else:
        set_by_path(local, spec["key"], float(level))

    builder = EpisodeBuilder(local, "test", seed=seed)
    fams = list(local.data.families)
    places = list(local.data.placements)
    n = int(level) if axis == "size" else int(local.data.node_sizes[0])
    eps = [builder.build(k, fams[k % len(fams)], places[k % len(places)], n)
           for k in range(n_episodes)]
    return local, eps


def threshold_of(levels: List[float], rewards: List[float], retain: float) -> float:
    """Highest level retaining `retain` of the nominal (level-0) reward."""
    if not rewards:
        return float("nan")
    base = rewards[0]
    if base <= 0:
        return float("nan")
    target = base * retain
    last_ok = levels[0] if rewards[0] >= target else float("nan")
    for i in range(1, len(levels)):
        if rewards[i] >= target:
            last_ok = levels[i]
        else:
            # interpolate between the last passing level and this one
            r0, r1 = rewards[i - 1], rewards[i]
            if r0 > r1:
                frac = (r0 - target) / (r0 - r1)
                return float(levels[i - 1] + frac * (levels[i] - levels[i - 1]))
            return float(levels[i - 1])
    return float(last_ok)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axis", choices=list(AXES), default="failure")
    ap.add_argument("--levels", type=float, nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--train-steps", type=int, default=None)
    ap.add_argument("--episodes", type=int, default=15, help="test episodes per level")
    ap.add_argument("--retain", type=float, default=0.70, help="fraction of nominal reward to retain")
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--out-dir", default="results_threshold")
    ap.add_argument("--device", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()

    cfg = load_config()
    for it in a.set:
        k, v = parse_override(it); set_by_path(cfg, k, v)
    if a.device: cfg["device"] = a.device
    if a.train_steps is not None: cfg["experiment"]["train_steps"] = int(a.train_steps)
    seeds = a.seeds if a.seeds is not None else list(cfg.experiment.seeds)
    levels = a.levels if a.levels is not None else AXES[a.axis]["levels"]
    fmt = AXES[a.axis]["fmt"]

    device = resolve_device(str(cfg.device))
    torch.set_num_threads(max(1, int(cfg.experiment.torch_threads)))
    specs = all_specs(cfg)
    if a.models:
        import fnmatch
        specs = [s for s in specs if any(fnmatch.fnmatch(s.name, p) for p in a.models)]

    print(f"device: {describe_device(device)}")
    print(f"axis={a.axis}  levels={levels}  seeds={seeds}  "
          f"{a.episodes} test episodes/level  retain={a.retain:.0%}")

    train_eps = load_split(cfg.data.dir, "train")
    steps = int(cfg.experiment.train_steps)
    out = ROOT / a.out_dir
    rows: List[Dict[str, Any]] = []
    started = time.time()

    # Regenerate one stressed test set per level, shared by every model and seed.
    print("\nbuilding stressed test sets...")
    stressed = {}
    for lv in levels:
        stressed[lv] = stressed_test_set(cfg, a.axis, lv, a.episodes, seed=90_000 + int(lv * 1000))
        print(f"  {a.axis}={lv:{fmt}}  {len(stressed[lv][1])} episodes  "
              f"nodes={stressed[lv][1][0].num_nodes}")

    for seed in seeds:
        print(f"\nseed {seed}")
        for spec in specs:
            np.random.seed(seed); torch.manual_seed(seed)
            import random as _r; _r.seed(seed)

            if spec.family == "heuristic":
                # the same rule the experiment runs (published form for own-config baselines)
                pol = _heuristic_for(spec.name, cfg, own=bool(spec.own_config))
                rng = np.random.default_rng(seed)
                fn = lambda obs, _p=pol, _r=rng: _p(obs, rng=_r)
                label = "rule-based"
            else:
                # train once, under nominal conditions
                bar = Progress(f"{spec.name} | seed {seed}", max(1, steps))
                agent = make_agent(cfg, spec, device)
                agent.learn(make_env(cfg, spec, train_eps, seed=seed), steps,
                            progress=bar.as_callback("training"), reward_fn=training_reward(spec))
                agent.eval(); bar.clear()
                fn = lambda obs, _a=agent: _a.act(obs, deterministic=True)[0]
                fn.reset_history = agent.reset_history  # type: ignore[attr-defined]
                label = f"trained {steps} steps"

            curve = []
            for lv in levels:
                lcfg, leps = stressed[lv]
                env = make_env(lcfg, spec, leps, seed=seed + 40_000)
                m, _ = evaluate(fn, env, min(a.episodes, len(leps)))
                curve.append(m["reward_mean"])
                rows.append({"model": spec.name, "family": spec.family, "seed": seed,
                             "axis": a.axis, "level": float(lv),
                             "reward_mean": m["reward_mean"],
                             "acceptance_ratio": m["acceptance_ratio"],
                             "feasible_normalized_acceptance": m["feasible_normalized_acceptance"],
                             "handoff_success_rate": m["handoff_success_rate"],
                             "mobility_stability_mean": m["mobility_stability_mean"]})
            thr = threshold_of([float(x) for x in levels], curve, a.retain)
            rows[-1]["threshold"] = thr
            print(f"  {spec.name:<38} {label:<20} "
                  + " ".join(f"{c:+.3f}" for c in curve)
                  + f"   threshold={thr:{fmt}}")

    # ------------------------------------------------------------- aggregate
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"threshold_{a.axis}_raw.csv", "w", newline="") as fh:
        keys = []
        for r in rows:
            for k in r:
                if k not in keys: keys.append(k)
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

    by: Dict[str, Dict[float, List[float]]] = {}
    for r in rows:
        by.setdefault(r["model"], {}).setdefault(r["level"], []).append(r["reward_mean"])

    summary = []
    for model, lv in by.items():
        means = [float(np.mean(lv[l])) for l in sorted(lv)]
        thr = threshold_of(sorted(lv), means, a.retain)
        # Retention under maximum stress separates models that degrade
        # gracefully from ones that collapse -- and unlike the threshold it does
        # not saturate when the first stressed level is already a cliff.
        retention = means[-1] / means[0] if means[0] > 0 else float("nan")
        row = {"model": model, "axis": a.axis, "threshold": thr,
               "retention_at_max": retention, "nominal_reward": means[0],
               "stressed_reward": means[-1], "retain": a.retain, "seeds": len(seeds)}
        for l, m in zip(sorted(lv), means):
            row[f"level_{l:g}"] = m
        summary.append(row)
    summary.sort(key=lambda r: -(r["retention_at_max"] if r["retention_at_max"] == r["retention_at_max"] else -1))
    with open(out / f"threshold_{a.axis}_summary.csv", "w", newline="") as fh:
        keys: List[str] = []
        for r in summary:
            for k in r:
                if k not in keys: keys.append(k)
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(summary)

    width = 38 + 11 * len(levels) + 19
    print("\n" + "=" * width)
    print(f"{'model':<38}" + "".join(f"{a.axis[:4]}={l:{fmt}}".rjust(11) for l in levels)
          + f"{'retained':>10}{'thresh':>9}")
    print("-" * width)
    for r in summary:
        cells = "".join(f"{r.get(f'level_{l:g}', float('nan')):>11.3f}" for l in levels)
        t, ret = r["threshold"], r["retention_at_max"]
        print(f"{r['model']:<38}{cells}{ret:>9.1%}"
              f"{(f'{t:{fmt}}' if t == t else 'never'):>9}")
    print("=" * width)
    print(f"\nretained  = reward at max stress / nominal reward  (graceful degradation)")
    print(f"thresh    = highest {a.axis} level still retaining {a.retain:.0%} of nominal")
    print(f"Both are relative to each model's OWN nominal, so a model that starts low and")
    print(f"degrades slowly can out-survive one that starts high and collapses. Read them")
    print(f"together with the absolute rewards in the curve.")
    print(f"\n{(time.time()-started)/60:.1f} min -> {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
