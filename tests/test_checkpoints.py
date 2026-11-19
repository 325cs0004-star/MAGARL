"""Checkpoints of trained policies (researcher, 19 Nov 2026; LIM-12 closed, lagging point L60).

Requirements CK-1 .. CK-12 of the SRS. A trained agent is saved after training and before any evaluation;
a saved agent evaluates exactly like the one in memory; saving changes no number; a replay with the
switches unchanged reproduces the original rows and summary exactly; a replay refuses a change to a
training-defining key and accepts the evaluation-only ones; replays are idempotent and can merge seed batches.
"""
import copy
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from config import load_config, set_by_path
from data.episodes import build_dataset, load_split
from evaluation import checkpoints as ck
from evaluation.registry import PROPOSED_NAME, all_specs
from evaluation.replay import changed_eval_keys, plan_replay, replay_variant, run_replay
from evaluation.runner import (agent_policy, evaluate, load_all_splits, make_agent, make_env, run_variant,
                               training_reward)

ROOT = Path(__file__).resolve().parent.parent
LEARNED = ["RL-IoT (PG, fixed attrs)", "Intell-Per-IoT (PG, typed attrs)", "GAT+PPO+Masking+Reward",
           "Hybrid GAT+PPO+NodeRankingPrior", "GAT+DSAC", "GAT+GRU+DSAC", PROPOSED_NAME]
RULES = ["NodeRanking", "Greedy"]
STEPS = 60
quiet = dict(log=lambda *a, **k: None, show_progress=False)


def tiny_cfg(data_dir=None, build=True):
    cfg = load_config()
    set_by_path(cfg, "experiment.policy_set", "own9")
    for k, v in (("data.train_episodes", 2), ("data.val_episodes", 1), ("data.test_episodes", 3),
                 ("experiment.val_episodes", 1), ("experiment.test_episodes", 2),
                 ("env.max_steps", 60), ("model.hidden_dim", 16), ("model.gat_heads", 2),
                 ("model.gat_layers", 1), ("dsac.min_replay_size", 32), ("dsac.batch_size", 8),
                 ("ppo.rollout_steps", 32), ("ppo.minibatch_size", 16), ("pg.update_every", 20),
                 ("experiment.train_steps", STEPS)):
        set_by_path(cfg, k, v)
    d = data_dir or tempfile.mkdtemp()
    if build:
        build_dataset(cfg, d, seed=29, log=lambda *a, **k: None)
    set_by_path(cfg, "data.dir", str(d))
    return cfg


def strip(row):
    return {k: v for k, v in row.items() if k not in ("wall_seconds", "_timeseries")}


def same_rows(test, a, b, msg=""):
    test.assertEqual(set(strip(a)), set(strip(b)), msg)
    for k in strip(a):
        test.assertEqual(a[k], b[k], f"{msg} {k}")
    test.assertEqual(a["_timeseries"], b["_timeseries"], f"{msg} timeseries")


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = tiny_cfg()
        cls.splits = load_all_splits(cls.cfg)
        cls.specs = {s.name: s for s in all_specs(cls.cfg)}
        cls.ckpt = Path(tempfile.mkdtemp()) / "checkpoints"
        # one training run per policy, saving on; the rows are the originals
        cls.rows = {n: run_variant(cls.cfg, cls.specs[n], 7, cls.splits, STEPS, checkpoint_dir=cls.ckpt, **quiet)
                    for n in LEARNED + RULES}


class Saving(Base):
    def test_default_config_saves(self):
        cfg = load_config()
        self.assertTrue(cfg.experiment.save_checkpoints)
        self.assertEqual(cfg.experiment.checkpoint_dir, "<results>/checkpoints")
        self.assertEqual(ck.resolve_checkpoint_dir(cfg, "res"), Path("res") / "checkpoints")
        off = load_config(overrides={"experiment.save_checkpoints": False})
        self.assertIsNone(ck.resolve_checkpoint_dir(off, "res"))
        own = load_config(overrides={"experiment.checkpoint_dir": "/data/ck"})
        self.assertEqual(ck.resolve_checkpoint_dir(own, "res"), Path("/data/ck"))

    def test_file_names_follow_the_smoke_models(self):
        self.assertEqual(ck.policy_slug("GAT+GRU+PPO (previous proposal)"), "GAT_GRU_PPO_previous_proposal")
        self.assertEqual(ck.policy_slug("RL-IoT (PG, fixed attrs)"), "RL_IoT_PG_fixed_attrs")
        slugs = [ck.policy_slug(n) for n in LEARNED + RULES]
        self.assertEqual(len(set(slugs)), len(slugs))
        pt, js = ck.checkpoint_paths("x", PROPOSED_NAME, 42)
        self.assertEqual(pt.name, "MAGARL_GAT_GRU_DSAC_CLPP__seed42.pt")
        self.assertEqual(js.name, "MAGARL_GAT_GRU_DSAC_CLPP__seed42.json")

    def test_learned_policies_write_pt_and_json_rules_write_json_only(self):
        for n in LEARNED:
            pt, js = ck.checkpoint_paths(self.ckpt, n, 7)
            self.assertTrue(pt.is_file(), n); self.assertTrue(js.is_file(), n)
            side = json.loads(js.read_text())
            self.assertEqual((side["kind"], side["policy"], side["seed"], side["train_steps"]),
                             ("learned", n, 7, STEPS))
        for n in RULES:
            pt, js = ck.checkpoint_paths(self.ckpt, n, 7)
            self.assertFalse(pt.exists(), n); self.assertTrue(js.is_file(), n)
            side = json.loads(js.read_text())
            self.assertEqual((side["kind"], side["checkpoint_file"], side["checkpoint_sha256"],
                              side["train_steps"]), ("rule", None, None, 0))

    def test_the_checkpoint_exists_before_the_first_evaluation(self):
        import evaluation.runner as runner
        real, seen = runner.evaluate, []

        def spy(*a, **k):
            seen.append(sorted(p.name for p in d.iterdir()))
            return real(*a, **k)
        d = Path(tempfile.mkdtemp())
        runner.evaluate = spy
        try:
            for n in ("GAT+DSAC", "NodeRanking"):
                seen.clear()
                run_variant(self.cfg, self.specs[n], 4, self.splits, STEPS, checkpoint_dir=d, **quiet)
                stem = ck.policy_slug(n) + "__seed4"
                self.assertIn(stem + ".json", seen[0], n)                  # sidecar before the first evaluation
                if n == "GAT+DSAC":
                    self.assertIn(stem + ".pt", seen[0], n)               # and the weights
        finally:
            runner.evaluate = real

    def test_sidecar_fields(self):
        for n in LEARNED + RULES:
            _, js = ck.checkpoint_paths(self.ckpt, n, 7)
            side = json.loads(js.read_text())
            spec = self.specs[n]
            for f in ("obs_profile", "reward_mode", "relief"):
                self.assertEqual(side[f], getattr(spec, f), n)
            self.assertEqual(side["own_config"], bool(spec.own_config))
            self.assertEqual(side["spec"]["name"], n)
            self.assertEqual(side["build"], ck.BUILD_NAME)
            self.assertEqual(side["torch_version"], torch.__version__)
            self.assertEqual(side["config_sha256"], ck.config_sha256(ck.training_view(self.cfg)))
            self.assertIn("saved_at_utc", side)
            self.assertTrue(side["dataset_sha256_16"])

    def test_sha256_in_the_sidecar_matches_the_file(self):
        for n in LEARNED:
            pt, js = ck.checkpoint_paths(self.ckpt, n, 7)
            side = json.loads(js.read_text())
            self.assertEqual(side["checkpoint_sha256"], hashlib.sha256(pt.read_bytes()).hexdigest(), n)
            self.assertEqual(side["checkpoint_bytes"], pt.stat().st_size, n)

    def test_save_time_is_outside_every_hash(self):
        n = PROPOSED_NAME
        a = ck.save_checkpoint(self.ckpt / "again", self.cfg, self.specs[n], 7, self._fresh_agent(n), STEPS)
        import time; time.sleep(1.1)
        agent = self._fresh_agent(n)
        b = ck.save_checkpoint(self.ckpt / "again", self.cfg, self.specs[n], 7, agent, STEPS)
        self.assertNotEqual(a["saved_at_utc"], b["saved_at_utc"])
        self.assertEqual(a["config_sha256"], b["config_sha256"])
        self.assertEqual(a["checkpoint_sha256"], b["checkpoint_sha256"])   # same weights, same bytes

    def _fresh_agent(self, name, steps=0):
        torch.manual_seed(7); np.random.seed(7); random.seed(7)
        spec = self.specs[name]
        agent = make_agent(self.cfg, spec, torch.device("cpu"))
        if steps:
            agent.learn(make_env(self.cfg, spec, self.splits["train"], seed=7), steps,
                        reward_fn=training_reward(spec))
        return agent

    def test_saving_draws_no_random_number(self):
        agent = self._fresh_agent(PROPOSED_NAME)
        before = (torch.get_rng_state().clone(), copy.deepcopy(np.random.get_state()), random.getstate())
        ck.save_checkpoint(tempfile.mkdtemp(), self.cfg, self.specs[PROPOSED_NAME], 7, agent, STEPS)
        after = (torch.get_rng_state(), np.random.get_state(), random.getstate())
        self.assertTrue(torch.equal(before[0], after[0]))
        self.assertEqual(before[1][0], after[1][0]); self.assertTrue(np.array_equal(before[1][1], after[1][1]))
        self.assertEqual(before[2], after[2])

    def test_checkpoint_holds_every_learned_tensor(self):
        # DSAC: actor (with the CLPP buffer), both critics, both targets, log_alpha
        pt, _ = ck.checkpoint_paths(self.ckpt, PROPOSED_NAME, 7)
        state = torch.load(pt, weights_only=True)["state"]
        self.assertEqual(set(state), {"actor", "q1", "q2", "q1_target", "q2_target", "log_alpha"})
        self.assertIn("clpp.weights", state["actor"])
        self.assertTrue(any(k.startswith("temporal.") for k in state["actor"]))     # the GRU
        pt, _ = ck.checkpoint_paths(self.ckpt, "GAT+PPO+Masking+Reward", 7)
        self.assertEqual(set(torch.load(pt, weights_only=True)["state"]), {"backbone", "critic"})
        pt, _ = ck.checkpoint_paths(self.ckpt, "RL-IoT (PG, fixed attrs)", 7)
        st = torch.load(pt, weights_only=True)["state"]
        self.assertEqual(set(st), {"net", "baseline"})


class SavedEqualsInMemory(Base):
    def _evaluate(self, spec, agent, seed=7):
        fn = agent_policy(agent)
        out = []
        for split, off in (("val", 20_000), ("test", 30_000)):
            env = make_env(self.cfg, spec, self.splits[split], seed=seed + off)
            out.append(evaluate(fn, env, 2 if split == "test" else 1))
        penv = make_env(self.cfg, spec, self.splits["test"], seed=seed + 30_000, provisions=True)
        out.append(evaluate(fn, penv, 2, bins=1))
        return out

    def test_load_then_evaluate_is_identical_for_every_learned_family(self):
        for name in LEARNED:
            spec = self.specs[name]
            torch.manual_seed(3); np.random.seed(3); random.seed(3)
            agent = make_agent(self.cfg, spec, torch.device("cpu"))
            agent.learn(make_env(self.cfg, spec, self.splits["train"], seed=3), STEPS,
                        reward_fn=training_reward(spec))
            d = Path(tempfile.mkdtemp())
            side = ck.save_checkpoint(d, self.cfg, spec, 3, agent, STEPS)
            mem = self._evaluate(spec, agent)
            torch.manual_seed(999)                         # a different generator state must not matter
            loaded = make_agent(self.cfg, spec, torch.device("cpu"))
            pt, _ = ck.checkpoint_paths(d, name, 3)
            ck.load_checkpoint(pt, side, loaded)
            self.assertEqual(mem, self._evaluate(spec, loaded), name)

    def test_loading_restores_every_tensor_bit_for_bit(self):
        for name in LEARNED:
            spec = self.specs[name]
            agent = make_agent(self.cfg, spec, torch.device("cpu"))
            agent.learn(make_env(self.cfg, spec, self.splits["train"], seed=3), STEPS,
                        reward_fn=training_reward(spec))
            d = Path(tempfile.mkdtemp())
            side = ck.save_checkpoint(d, self.cfg, spec, 3, agent, STEPS)
            loaded = make_agent(self.cfg, spec, torch.device("cpu"))
            ck.load_checkpoint(ck.checkpoint_paths(d, name, 3)[0], side, loaded)
            a, b = agent.checkpoint_state(), loaded.checkpoint_state()

            def same(x, y):
                if isinstance(x, dict):
                    self.assertEqual(set(x), set(y)); [same(x[k], y[k]) for k in x]
                elif isinstance(x, torch.Tensor):
                    self.assertTrue(torch.equal(x, y), name)
                else:
                    self.assertEqual(x, y, name)
            same(a, b)

    def test_saving_on_and_off_give_identical_rows(self):
        for name in LEARNED + RULES:
            off = run_variant(self.cfg, self.specs[name], 7, self.splits, STEPS, checkpoint_dir=None, **quiet)
            same_rows(self, self.rows[name], off, name)


class Replay(Base):
    def replay(self, cfg=None, dirs=None, out=None, **kw):
        cfg = cfg or self.cfg
        return run_replay(cfg, dirs or [self.ckpt], out or tempfile.mkdtemp(), self.splits,
                          log=lambda *a, **k: None, **kw)

    def test_replay_with_unchanged_switches_reproduces_every_row(self):
        for name in LEARNED + RULES:
            pt, js = ck.checkpoint_paths(self.ckpt, name, 7)
            side = ck.read_sidecar(js)
            row = replay_variant(self.cfg, self.specs[name], 7, self.splits, side, pt, log=lambda *a, **k: None)
            same_rows(self, self.rows[name], row, name)

    def test_replay_writes_the_same_result_set_as_the_run(self):
        from scripts.run_experiment import write_result_set
        orig = Path(tempfile.mkdtemp())
        write_result_set(self.cfg, [copy.deepcopy(self.rows[n]) for n in sorted(self.rows, key=lambda n: list(self.specs).index(n))],
                         orig)
        rep = Path(tempfile.mkdtemp())
        self.replay(out=rep)
        for f in ("summary.csv", "significance_vs_proposed.csv", "timeseries.csv"):
            self.assertEqual((orig / f).read_text(), (rep / f).read_text(), f)
        import csv
        with open(orig / "per_seed_results.csv", newline="") as fa, open(rep / "per_seed_results.csv", newline="") as fb:
            a, b = list(csv.reader(fa)), list(csv.reader(fb))
        self.assertEqual(len(a), len(b))
        self.assertEqual(a[0], b[0])
        col = a[0].index("wall_seconds")                                  # the one column that is a clock
        for x, y in zip(a, b):
            x[col] = y[col] = ""
            self.assertEqual(x, y)

    def test_replay_refuses_a_training_key_change(self):
        for key, val in (("ppo.lr", 0.01), ("reward.accept", 2.0), ("env.capacity_in_mask", True),
                         ("model.hidden_dim", 32), ("dsac.alpha", 0.5), ("experiment.train_steps", 61),
                         ("own_config.charge_lost_evictions", True), ("pg.own_attributes", False),
                         ("env.fix_handoff_lifecyle", True)):          # a mistyped key is refused (LIM-13)
            cfg = copy.deepcopy(self.cfg)
            set_by_path(cfg, key, val)
            with self.assertRaises(ck.CheckpointError, msg=key) as cm:
                plan_replay(cfg, [self.ckpt])
            self.assertIn(key, str(cm.exception))
            self.assertFalse(Path("results_should_not_exist").exists())

    def test_replay_accepts_evaluation_only_changes(self):
        cfg = copy.deepcopy(self.cfg)
        for key, val in (("env.fix_handoff_lifecycle", True), ("experiment.test_episodes", 1),
                         ("experiment.val_episodes", 1), ("experiment.timeseries_bins", 5),
                         ("own_config.provisions_view", False), ("data.transfer_node_sizes", [40]),
                         ("device", "cpu"), ("experiment.torch_threads", 2)):
            set_by_path(cfg, key, val)
        plan = plan_replay(cfg, [self.ckpt])
        self.assertEqual(len(plan), len(LEARNED + RULES))
        changed = changed_eval_keys(cfg, plan[0][3])
        self.assertIn("env.fix_handoff_lifecycle", changed)
        self.assertEqual(changed["env.fix_handoff_lifecycle"], (False, True))
        # and the replay itself runs, with the second view off and one test episode
        out = Path(tempfile.mkdtemp())
        summary = run_replay(cfg, [self.ckpt], out, load_all_splits(cfg), log=lambda *a, **k: None)
        self.assertEqual(len(summary), len(LEARNED + RULES))
        header = (out / "per_seed_results.csv").read_text().splitlines()[0]
        self.assertNotIn("prov_reward_mean", header)
        self.assertIn("tx40_reward_mean", header); self.assertNotIn("tx90_reward_mean", header)

    def test_the_lifecycle_switch_changes_the_replayed_evaluation_only(self):
        # a corrected-lifecycle replay of a policy trained under the old lifecycle: the numbers move
        # (the proposed policy's handoffs), the weights and the training columns do not
        cfg = copy.deepcopy(self.cfg)
        set_by_path(cfg, "failure.node_failure_prob", 0.10)
        spec = self.specs[PROPOSED_NAME]
        d = Path(tempfile.mkdtemp())
        run_variant(cfg, spec, 7, self.splits, STEPS, checkpoint_dir=d, **quiet)
        pt, js = ck.checkpoint_paths(d, spec.name, 7)
        side = ck.read_sidecar(js)
        fixed = copy.deepcopy(cfg)
        set_by_path(fixed, "env.fix_handoff_lifecycle", True)
        old = replay_variant(cfg, spec, 7, self.splits, side, pt, log=lambda *a, **k: None)
        new = replay_variant(fixed, spec, 7, self.splits, side, pt, log=lambda *a, **k: None)
        self.assertEqual(ck.sha256_file(pt), side["checkpoint_sha256"])
        self.assertEqual((old["train_steps"], new["train_steps"]), (STEPS, STEPS))
        self.assertNotEqual(old["test_handoff_success_rate"], new["test_handoff_success_rate"])
        self.assertEqual(ck.config_sha256(ck.training_view(cfg)), ck.config_sha256(ck.training_view(fixed)))

    def test_replay_refuses_a_damaged_missing_or_foreign_checkpoint(self):
        d = Path(tempfile.mkdtemp()) / "c"
        spec = self.specs["GAT+DSAC"]
        agent = make_agent(self.cfg, spec, torch.device("cpu"))
        side = ck.save_checkpoint(d, self.cfg, spec, 5, agent, STEPS)
        pt, js = ck.checkpoint_paths(d, spec.name, 5)
        data = bytearray(pt.read_bytes()); data[len(data) // 2] ^= 0xFF
        pt.write_bytes(bytes(data))
        with self.assertRaises(ck.CheckpointError) as cm:
            replay_variant(self.cfg, spec, 5, self.splits, side, pt, log=lambda *a, **k: None)
        self.assertIn("sha256", str(cm.exception))
        pt.unlink()
        with self.assertRaises(ck.CheckpointError) as cm:
            plan_replay(self.cfg, [d])
        self.assertIn("missing", str(cm.exception))

    def test_replay_refuses_a_different_policy_specification_or_dataset(self):
        d = Path(tempfile.mkdtemp()) / "c"
        spec = self.specs["GAT+DSAC"]
        ck.save_checkpoint(d, self.cfg, spec, 5, make_agent(self.cfg, spec, torch.device("cpu")), STEPS)
        js = ck.checkpoint_paths(d, spec.name, 5)[1]
        side = json.loads(js.read_text())
        side["spec"]["relief"] = "none"
        js.write_text(json.dumps(side))
        with self.assertRaises(ck.CheckpointError) as cm:
            plan_replay(self.cfg, [d])
        self.assertIn("specification", str(cm.exception))
        side["spec"]["relief"] = spec.relief
        side["dataset_sha256_16"]["test"] = "0" * 16
        js.write_text(json.dumps(side))
        with self.assertRaises(ck.CheckpointError) as cm:
            plan_replay(self.cfg, [d])
        self.assertIn("test", str(cm.exception))
        self.assertEqual(len(plan_replay(self.cfg, [d], ignore_dataset=True)), 1)

    def test_replay_is_idempotent_and_recomputes_only_what_changed(self):
        out = Path(tempfile.mkdtemp())
        log1, log2, log3 = [], [], []
        self.replay(out=out)
        first = {f.name: f.read_text() for f in out.glob("*.csv")}
        before = {f.name: f.stat().st_mtime_ns for f in (out / "replay_jobs").glob("*.json")}
        run_replay(self.cfg, [self.ckpt], out, self.splits, log=lambda *a, **k: log2.append(a[0]))
        second = {f.name: f.read_text() for f in out.glob("*.csv")}
        self.assertEqual(first, second)                                 # same files
        self.assertTrue(all("reused" in m for m in log2) and len(log2) == len(LEARNED + RULES))
        self.assertEqual(before, {f.name: f.stat().st_mtime_ns for f in (out / "replay_jobs").glob("*.json")})
        cfg = copy.deepcopy(self.cfg); set_by_path(cfg, "experiment.test_episodes", 1)
        run_replay(cfg, [self.ckpt], out, self.splits, log=lambda *a, **k: log3.append(a[0]))
        self.assertTrue(all("reused" not in m for m in log3))           # other switches: recomputed
        # the checkpoints are never touched by a replay
        for n in LEARNED:
            pt, js = ck.checkpoint_paths(self.ckpt, n, 7)
            self.assertEqual(ck.read_sidecar(js)["checkpoint_sha256"], ck.sha256_file(pt))

    def test_seed_batches_in_separate_folders_replay_as_one(self):
        names = ["NodeRanking", "GAT+DSAC", "RL-IoT (PG, fixed attrs)"]
        a, b, both = (Path(tempfile.mkdtemp()) / "checkpoints" for _ in range(3))
        for seed, d in ((11, a), (12, b)):
            for n in names:
                for target in (d, both):
                    run_variant(self.cfg, self.specs[n], seed, self.splits, STEPS, checkpoint_dir=target, **quiet)
        out_ab, out_both = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        sa = run_replay(self.cfg, [a, b], out_ab, self.splits, log=lambda *a, **k: None)
        sb = run_replay(self.cfg, [both], out_both, self.splits, log=lambda *a, **k: None)
        self.assertIsNotNone(sa); self.assertIsNotNone(sb)
        self.assertEqual((out_ab / "summary.csv").read_text(), (out_both / "summary.csv").read_text())
        n_rows = len((out_ab / "per_seed_results.csv").read_text().splitlines()) - 1
        self.assertEqual(n_rows, 6)
        with self.assertRaises(ck.CheckpointError):                     # the same pair twice
            plan_replay(self.cfg, [a, both])
        self.assertEqual(len(plan_replay(self.cfg, [a, b], seeds=[12])), 3)
        self.assertEqual(len(plan_replay(self.cfg, [a, b], models=["GAT+*"])), 2)


class EndToEnd(unittest.TestCase):
    def test_run_experiment_saves_and_replay_script_reproduces_the_summary(self):
        cfg = tiny_cfg()
        d = cfg.data.dir
        res, rep = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp()) / "replay"
        py = str(ROOT / ".venv" / "bin" / "python")
        if not Path(py).exists():
            py = sys.executable
        common = ["--set", f"data.dir={d}", "data.train_episodes=2", "data.val_episodes=1",
                  "data.test_episodes=3", "env.max_steps=60", "model.hidden_dim=16", "model.gat_heads=2",
                  "model.gat_layers=1", "dsac.min_replay_size=32", "dsac.batch_size=8"]
        run = subprocess.run([py, "scripts/run_experiment.py", "--smoke", "--out-dir", str(res),
                              "--models", "NodeRanking", "RL-IoT*", "GAT+DSAC"] + common,
                             cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout[-1500:] + run.stderr[-1500:])
        ckdir = res / "checkpoints"
        self.assertEqual(sorted(p.name for p in ckdir.iterdir()),
                         ["GAT_DSAC__seed0.json", "GAT_DSAC__seed0.pt", "NodeRanking__seed0.json",
                          "RL_IoT_PG_fixed_attrs__seed0.json", "RL_IoT_PG_fixed_attrs__seed0.pt"])
        r = subprocess.run([py, "scripts/replay_checkpoints.py", "--checkpoints", str(ckdir),
                            "--out-dir", str(rep)], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        self.assertIn("evaluation switches unchanged", r.stdout)
        for f in ("summary.csv", "significance_vs_proposed.csv", "timeseries.csv"):
            self.assertEqual((res / f).exists(), (rep / f).exists(), f)   # no proposed row: no test file
            if (res / f).exists():
                self.assertEqual((res / f).read_text(), (rep / f).read_text(), f)
        # a training key is refused with exit code 2 and no result file
        bad = subprocess.run([py, "scripts/replay_checkpoints.py", "--checkpoints", str(ckdir),
                              "--out-dir", str(rep.parent / "bad"), "--set", "ppo.lr=0.5"],
                             cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(bad.returncode, 2)
        self.assertIn("ppo.lr", bad.stdout)
        self.assertFalse((rep.parent / "bad" / "summary.csv").exists())


class Anchors(unittest.TestCase):
    """The letter15 learner anchors (SRS 4) hold, with a checkpoint written in between."""
    EXPECT = {"GAT+DSAC": "04fe4b43a5624ce0", "MAGARL GAT+GRU+DSAC+CLPP": "5db72f0b721c4705",
              "GAT+PPO+Masking+Reward": "600dcb68f87019c4", "RL-IoT (PG, fixed attrs)": "bb553eb89ff47322",
              "Hybrid GAT+PPO+NodeRankingPrior": "77f46729adb79286"}

    def test_learner_hashes_are_unchanged_by_saving(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)           # the anchors were measured on one thread (summation order)
        try:
            self._anchors()
        finally:
            torch.set_num_threads(threads)

    def _anchors(self):
        cfg = load_config()
        set_by_path(cfg, "experiment.policy_set", "letter15")
        for k, v in (("data.train_episodes", 2), ("data.val_episodes", 1), ("data.test_episodes", 2),
                     ("env.max_steps", 100), ("model.hidden_dim", 16), ("model.gat_heads", 2),
                     ("model.gat_layers", 1), ("dsac.min_replay_size", 32), ("dsac.batch_size", 8),
                     ("ppo.rollout_steps", 64), ("ppo.minibatch_size", 16), ("pg.update_every", 20)):
            set_by_path(cfg, k, v)
        d = tempfile.mkdtemp(); build_dataset(cfg, d, seed=23, log=lambda *a, **k: None)
        train = load_split(d, "train")
        specs = {s.name: s for s in all_specs(cfg)}
        for name, want in self.EXPECT.items():
            spec = specs[name]
            torch.manual_seed(42); np.random.seed(42); random.seed(42)
            agent = make_agent(cfg, spec, torch.device("cpu"))
            agent.learn(make_env(cfg, spec, train, seed=42), 200, progress=None, reward_fn=training_reward(spec))
            ck.save_checkpoint(tempfile.mkdtemp(), cfg, spec, 42, agent, 200)       # saved before the hash
            h = hashlib.sha256()
            for k, p in sorted(agent.state_dict().items()):
                h.update(k.encode()); h.update(np.round(p.detach().cpu().numpy().astype(np.float64), 7).tobytes())
            self.assertEqual(h.hexdigest()[:16], want, name)


if __name__ == "__main__":
    unittest.main()
