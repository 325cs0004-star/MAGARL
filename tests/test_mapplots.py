"""Map recorder, map plots and result figures (researcher, 19 Nov 2026; build v4, lagging point L61).

Requirements MP-1 .. MP-10 of the SRS. The recorder is observe-only (metrics identical with and without
it); it records one representative episode per layout, the same ids for every policy and seed; its npz
files have a fixed schema; each map function and each figure writes files; plotting never fails a run
(no matplotlib, or an error inside plotting); the standalone script redraws from saved files.
"""
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from config import load_config, set_by_path
from data.episodes import build_dataset
from evaluation import mapplots, resultfigs
from evaluation.registry import PROPOSED_NAME, all_specs
from evaluation.runner import (agent_policy, evaluate, load_all_splits, make_agent, make_env, rule_policy,
                               run_variant)

ROOT = Path(__file__).resolve().parent.parent
quiet = dict(log=lambda *a, **k: None, show_progress=False)
_STATE = {}


def tiny_cfg():
    cfg = load_config()
    set_by_path(cfg, "experiment.policy_set", "own9")
    for k, v in (("data.train_episodes", 2), ("data.val_episodes", 1), ("data.test_episodes", 4),
                 ("experiment.val_episodes", 1), ("experiment.test_episodes", 4),
                 ("env.max_steps", 40), ("model.hidden_dim", 16), ("model.gat_heads", 2),
                 ("model.gat_layers", 1), ("dsac.min_replay_size", 32), ("dsac.batch_size", 8),
                 ("experiment.train_steps", 40)):
        set_by_path(cfg, k, v)
    d = tempfile.mkdtemp()
    build_dataset(cfg, d, seed=29, log=lambda *a, **k: None)
    set_by_path(cfg, "data.dir", str(d))
    return cfg


def world():
    if not _STATE:
        cfg = tiny_cfg()
        _STATE.update(cfg=cfg, splits=load_all_splits(cfg))
    return _STATE["cfg"], _STATE["splits"]


def spec_of(cfg, name):
    return next(s for s in all_specs(cfg) if s.name == name)


def strip(d):
    return {k: v for k, v in d.items() if k != "wall_seconds"}


class RecorderObserveOnly(unittest.TestCase):
    def test_metrics_identical_rule_and_learned(self):
        cfg, splits = world()
        for name in ("NodeRanking", "GAT+DSAC"):
            spec = spec_of(cfg, name)
            outs = []
            for rec_on in (False, True):
                if spec.family == "heuristic":
                    fn = rule_policy(cfg, spec, 3)
                else:
                    import torch
                    torch.manual_seed(3)
                    fn = agent_policy(make_agent(cfg, spec, torch.device("cpu")))
                env = make_env(cfg, spec, splits["test"], seed=30_003)
                rec = None
                if rec_on:
                    d = tempfile.mkdtemp()
                    rec = mapplots.make_recorder(cfg, spec, 3, splits, d)
                outs.append(evaluate(fn, env, 4, bins=5, observer=rec))
                if rec_on:
                    self.assertGreater(len(rec.written), 0)
            self.assertEqual(outs[0][0], outs[1][0], name)
            self.assertEqual(outs[0][1], outs[1][1], name)

    def test_recorder_draws_no_random_number(self):
        cfg, splits = world()
        spec = spec_of(cfg, "NodeRanking")
        env = make_env(cfg, spec, splits["test"], seed=30_003)
        rec = mapplots.make_recorder(cfg, spec, 3, splits, tempfile.mkdtemp())
        evaluate(rule_policy(cfg, spec, 3), env, 4, bins=1, observer=rec)
        st_env = env.rng.bit_generator.state
        env2 = make_env(cfg, spec, splits["test"], seed=30_003)
        evaluate(rule_policy(cfg, spec, 3), env2, 4, bins=1)
        self.assertEqual(st_env, env2.rng.bit_generator.state)

    def test_broken_recorder_never_fails_the_run(self):
        cfg, splits = world()
        spec = spec_of(cfg, "NodeRanking")
        rec = mapplots.make_recorder(cfg, spec, 3, splits, tempfile.mkdtemp())
        with mock.patch.object(mapplots.MapRecorder, "_frame", side_effect=RuntimeError("boom")):
            env = make_env(cfg, spec, splits["test"], seed=30_003)
            m, _ = evaluate(rule_policy(cfg, spec, 3), env, 4, bins=1, observer=rec)
        env = make_env(cfg, spec, splits["test"], seed=30_003)
        ref, _ = evaluate(rule_policy(cfg, spec, 3), env, 4, bins=1)
        self.assertEqual(m, ref)
        self.assertIsNotNone(rec.broken)


class Selection(unittest.TestCase):
    def test_one_episode_per_layout_same_for_every_policy(self):
        cfg, splits = world()
        w = mapplots.representative_episodes(splits["test"], 4)
        self.assertEqual(sorted(w.values()), sorted(mapplots.LAYOUTS))
        for name in ("NodeRanking", "GAT+DSAC", PROPOSED_NAME):
            r = mapplots.make_recorder(cfg, spec_of(cfg, name), 5, splits, "x")
            self.assertEqual(r.wanted, w)
        # a layout beyond n_test is skipped
        self.assertEqual(sorted(mapplots.representative_episodes(splits["test"], 2).values()),
                         ["clustered", "uniform"])

    def test_off_without_maps_dir(self):
        cfg, splits = world()
        self.assertIsNone(mapplots.make_recorder(cfg, spec_of(cfg, "Greedy"), 1, splits, None))


def make_results(maps=True):
    """A tiny result folder from real runs: two policies, two seeds' worth of one seed."""
    cfg, splits = world()
    out = Path(tempfile.mkdtemp())
    rows = []
    for name in ("NodeRanking", "Greedy"):
        rows.append(run_variant(cfg, spec_of(cfg, name), 1, splits, 0,
                                maps_dir=(out / "map_data") if maps else None, **quiet))
    return cfg, out, rows


class Files(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.out, cls.rows = make_results()

    def test_rows_identical_with_and_without_recording(self):
        _, _, plain = make_results(maps=False)
        for a, b in zip(self.rows, plain):
            a, b = dict(a), dict(b)
            a.pop("_timeseries"); b.pop("_timeseries")
            self.assertEqual(strip(a), strip(b))

    def test_npz_schema(self):
        files = sorted((self.out / "map_data").glob("*.npz"))
        self.assertEqual(len(files), 8)                       # 2 policies x 4 layouts
        r = mapplots.load_run(files[0])
        m = r["meta"]
        n, T = m["n"], m["steps"]
        self.assertEqual(r["pos"].shape, (T + 1, n, 2))
        for k in ("failed", "asleep", "load"):
            self.assertEqual(r[k].shape, (T + 1, n))
        for k in ("act", "accepted", "src", "handoff", "ho_ok", "ho_drop", "churn", "rebuilt", "has_request"):
            self.assertEqual(r[k].shape[0], T, k)
        self.assertEqual(r["src_xy"].shape, (T, 2))
        S = len(r["snap_frame"])
        self.assertGreaterEqual(S, 2)
        self.assertEqual(len(r["snap_ptr"]), S + 1)
        self.assertEqual(r["snap_attr"].shape[1], 4)
        self.assertEqual(len(r["snap_pl"]), r["snap_ptr"][-1])
        self.assertEqual(m["area"], 1000.0)
        self.assertIn(m["layout"], mapplots.LAYOUTS)
        self.assertTrue(all(int(j) % 2 == 1 or int(j) == 0 for j in r["snap_frame"]))   # links match positions

    def test_each_map_function_writes_pdf_and_png(self):
        data = mapplots.load_map_data(self.out / "map_data")
        self.assertEqual(sorted(data), sorted(mapplots.LAYOUTS))
        plt = mapplots._mpl()
        o = self.out / "maps_direct"
        for fn, stem in ((mapplots.plot_topology, "map_topology"), (mapplots.plot_allocation, "map_allocation"),
                         (mapplots.plot_pathloss, "map_pathloss"), (mapplots.plot_mobility, "map_mobility")):
            files = fn(data, o, plt)
            self.assertEqual(len(files), 8, fn.__name__)
            for lay in mapplots.LAYOUTS:
                for ext in ("pdf", "png"):
                    p = o / f"{stem}_{lay}.{ext}"
                    self.assertTrue(p.is_file() and p.stat().st_size > 2000, p)

    def test_standalone_script(self):
        res = Path(tempfile.mkdtemp())
        import shutil
        shutil.copytree(self.out / "map_data", res / "map_data")
        self._summary(res)
        cp = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_plots.py"), str(res)],
                            capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertEqual(len(list((res / "maps").glob("*.png"))), 16)
        self.assertTrue((res / "figures" / "fig_overall.pdf").is_file())

    @staticmethod
    def _summary(res, names=("NodeRanking", "Greedy"), drop=(), extra=()):
        rows = []
        for i, nm in enumerate(list(names) + list(extra)):
            r = {"model": nm, "family": "heuristic", "proposed": "False", "test_reward_mean_mean": 0.3 + 0.05 * i,
                 "test_acceptance_ratio_mean": 0.4 + 0.03 * i}
            for lay in ("uniform", "clustered", "grid", "corridor"):
                r[f"test_place_{lay}_reward_mean_mean"] = 0.2 + 0.03 * i
            for c in ("reward_mean", "acceptance_ratio", "mobility_stability_mean", "handoff_success_rate"):
                r[f"test_{c}_mean"] = 0.4; r[f"tx40_{c}_mean"] = 0.3; r[f"tx90_{c}_mean"] = 0.45
            for c in ("path_hops_mean", "migration_hops_mean", "sla_violation_rate", "wireless_sla_violation_rate",
                      "handoff_drop_rate", "blocked_by_sleep_rate", "night_sleep_ratio", "day_sleep_ratio",
                      "night_acceptance_ratio", "day_acceptance_ratio"):
                r[f"test_{c}_mean"] = 0.1 * (i + 1)
            for d in drop:
                r.pop(d, None)
            rows.append(r)
        rows[0]["proposed"] = "True"
        keys = list(rows[0])
        with open(res / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
        with open(res / "timeseries.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["model", "family", "seed", "bin", "episode_fraction", "reward_mean",
                                            "acceptance_ratio"])
            for nm in list(names) + list(extra):
                for b in range(1, 6):
                    w.writerow([nm, "heuristic", 1, b, b / 5, 0.3 + 0.02 * b, 0.4])

    def test_figures_generic_names_and_missing_columns(self):
        names = ["MAGARL GAT+GRU+DSAC+CLPP", "Some New Policy (variant 7)", "NodeRanking", "Random"] + \
                [f"Extra policy {i}" for i in range(11)]            # 15 policies, unknown names
        res = Path(tempfile.mkdtemp())
        self._summary(res, names=names)
        msgs = []
        files = resultfigs.make_result_figures(res, log=msgs.append)
        self.assertEqual(len(files), 12, msgs)
        # missing tx columns and missing timeseries -> skipped with one line each, no exception
        res2 = Path(tempfile.mkdtemp())
        self._summary(res2, drop=[f"tx{s}_{c}_mean" for s in (40, 90) for c in
                                  ("reward_mean", "acceptance_ratio", "mobility_stability_mean",
                                   "handoff_success_rate")])
        (res2 / "timeseries.csv").unlink()
        msgs = []
        files = resultfigs.make_result_figures(res2, log=msgs.append)
        names_ = {Path(f).stem for f in files}
        self.assertNotIn("fig_scale", names_); self.assertNotIn("fig_episode", names_)
        self.assertIn("fig_overall", names_)
        self.assertTrue(any("fig_scale" in m for m in msgs) and any("fig_episode" in m for m in msgs), msgs)
        self.assertEqual(len(files), 8)

    def test_no_matplotlib_prints_one_line_and_returns(self):
        msgs = []
        with mock.patch.dict(sys.modules, {"matplotlib": None}):
            out = mapplots.plot_all(self.out, log=msgs.append)
        self.assertEqual((out["maps"], out["figures"]), ([], []))
        self.assertEqual(len(out["skipped"]), 1)
        self.assertEqual(len(msgs), 1)
        self.assertIn("matplotlib", msgs[0])

    def test_plot_error_is_caught(self):
        msgs = []
        with mock.patch.object(mapplots, "plot_maps", side_effect=RuntimeError("boom")):
            out = mapplots.plot_all(self.out, log=msgs.append)
        self.assertEqual(out["maps"], [])
        self.assertTrue(any("boom" in m for m in msgs))
        self.assertTrue(any("boom" in m for m in out["skipped"]))


if __name__ == "__main__":
    unittest.main()
