"""Served-ratio accounting (3 Nov 2026): the counters add up, and they change nothing else."""
from __future__ import annotations

import tempfile
import unittest

import numpy as np

from config import load_config, set_by_path
from data.episodes import build_dataset, load_split
from evaluation.registry import all_specs
from evaluation.runner import _heuristic_for, evaluate, make_env


class ServedRatioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        set_by_path(cls.cfg, "experiment.policy_set", "letter15")   # tests the base's 15 rows
        for k, v in (("data.train_episodes", 2), ("data.val_episodes", 1), ("data.test_episodes", 3)):
            set_by_path(cls.cfg, k, v)
        cls.dir = tempfile.mkdtemp()
        build_dataset(cls.cfg, cls.dir, seed=11, log=lambda *a, **k: None)
        cls.test = load_split(cls.dir, "test")

    def run_policy(self, name):
        spec = {s.name: s for s in all_specs(self.cfg)}[name]
        env = make_env(self.cfg, spec, self.test, seed=30_011)
        rng = np.random.default_rng(11)
        policy = _heuristic_for(name, self.cfg)
        summary, _ = evaluate(lambda obs: policy(obs, rng=rng), env, len(self.test))
        return env, summary

    def test_every_admitted_request_has_one_outcome(self):
        for name in ("Greedy", "Random", "NodeRanking"):
            _, s = self.run_policy(name)
            outcomes = (s["served_count"] + s["dropped_after_admission_count"]
                        + s["expired_after_admission_count"] + s["ongoing_at_end_count"])
            self.assertAlmostEqual(s["new_admitted_count"], outcomes, places=9, msg=name)

    def test_ratios_are_proportions_and_served_never_exceeds_admitted(self):
        for name in ("Greedy", "NodeRanking"):
            _, s = self.run_policy(name)
            self.assertTrue(0.0 <= s["served_ratio"] <= 1.0)
            self.assertTrue(0.0 <= s["served_after_admission"] <= 1.0)
            self.assertLessEqual(s["served_count"], s["new_admitted_count"])
            self.assertLessEqual(s["new_admitted_count"], s["new_arrival_count"])
            self.assertLessEqual(s["displaced_arrival_count"], s["new_arrival_count"])

    def test_arrivals_equal_the_profile(self):
        _, s = self.run_policy("Greedy")
        expected = []
        for ep in self.test:
            a = getattr(ep, "arrivals", None)
            expected.append(float(len(ep.requests)) if a is None or not len(a)
                            else float(np.asarray(a[: len(ep.requests)]).sum()))
        self.assertAlmostEqual(s["new_arrival_count"], float(np.mean(expected)), places=9)


if __name__ == "__main__":
    unittest.main()
