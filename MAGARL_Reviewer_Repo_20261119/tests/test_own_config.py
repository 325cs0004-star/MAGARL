"""Own configuration of the baselines (researcher, 17 Nov 2026; L58).

The 11-policy set; baselines in their published form (NodeRank, greedy node mapping, Cao et al.'s
attribute matrix), trained on their own objective, observing no MAGARL cross-layer column, and run
without the researcher's provisions (no SON; evicted tasks re-offered only by AlwaysMigrate's own
rule) in the same world; MAGARL and its ablations unchanged; the second evaluation view with the
provisions on; and the letter15 set reproducing the ServedRatio base exactly."""
import hashlib
import json
import tempfile
import unittest

import numpy as np
import torch

from baselines.heuristics import PUBLISHED
from baselines.published import (CAO_SETS, RL_IOT_SET, noderank, resource_bandwidth_product,
                                 topology_attributes)
from config import load_config, set_by_path
from data.episodes import build_dataset, load_split
from env.iot_env import (BASIC_ZERO_EDGE, BASIC_ZERO_NODE, BASIC_ZERO_SERVICE, EpisodeIoTEnv)
from evaluation.registry import PROPOSED_NAME, all_specs
from evaluation.runner import _heuristic_for, evaluate, make_agent, make_env, run_variant

# Digest of tests' replay in the ServedRatio base (MAGARL_v218_MP_Enhanced_20261104_ServedRatio_v1,
# as left on 16 Nov 2026 10:41), computed on 17 Nov 2026 with the same procedure as letter15_digest.
BASE_DIGEST = "2d875f93064d5ea9"
OWN11 = ["NodeRanking", "Greedy", "AlwaysMigrate", "NeverMigrate", "RL-IoT (PG, fixed attrs)",
         "Intell-Per-IoT (PG, typed attrs)", "GAT+PPO+Masking+Reward",
         "Hybrid GAT+PPO+NodeRankingPrior", "GAT+DSAC", "GAT+GRU+DSAC", PROPOSED_NAME]


def small_data(policy_set="own11", fail=None, steps=120, test_eps=4, seed=17):
    cfg = load_config()
    set_by_path(cfg, "experiment.policy_set", policy_set)
    for k, v in (("data.train_episodes", 2), ("data.val_episodes", 1), ("data.test_episodes", test_eps),
                 ("env.max_steps", steps), ("model.hidden_dim", 16), ("model.gat_heads", 2),
                 ("model.gat_layers", 1)):
        set_by_path(cfg, k, v)
    if fail is not None:
        set_by_path(cfg, "failure.node_failure_prob", fail)
    d = tempfile.mkdtemp()
    build_dataset(cfg, d, seed=seed, log=lambda *a, **k: None)
    return cfg, {s: load_split(d, s) for s in ("train", "val", "test")}


OWN9 = [n for n in OWN11 if n not in ("AlwaysMigrate", "NeverMigrate")]


class Registry(unittest.TestCase):
    def test_default_set_is_own9(self):
        self.assertEqual(load_config().experiment.policy_set, "own9")
        self.assertEqual([s.name for s in all_specs(load_config())], OWN9)

    def test_the_nine_policies(self):
        cfg = load_config(overrides={"experiment.policy_set": "own9"})
        specs = all_specs(cfg)
        self.assertEqual([s.name for s in specs], OWN9)
        self.assertEqual(len(specs), 9)
        by = {s.name: s for s in specs}
        by11 = {s.name: s for s in all_specs(load_config(overrides={"experiment.policy_set": "own11"}))}
        for name in OWN9:                      # same specifications as in own11
            self.assertEqual(by[name], by11[name], name)
        own = {s.name for s in specs if s.own_config}
        self.assertEqual(own, set(OWN9[:6]))                       # the 6 baselines
        for name in OWN9[:6]:
            self.assertEqual((by[name].obs_profile, by[name].relief), ("basic", "none"), name)
        for name in OWN9[6:]:
            self.assertEqual((by[name].relief, by[name].obs_profile), ("all", "magarl"), name)
        for name in ("RL-IoT (PG, fixed attrs)", "Intell-Per-IoT (PG, typed attrs)",
                     "GAT+PPO+Masking+Reward", "Hybrid GAT+PPO+NodeRankingPrior"):
            self.assertEqual(by[name].reward_mode, "revenue_cost", name)
        self.assertNotIn("AlwaysMigrate", by); self.assertNotIn("NeverMigrate", by)
        seeds = list(load_config().experiment.seeds)
        self.assertEqual(seeds, list(range(42, 84)))

    def test_a_kept_policy_does_not_depend_on_the_set(self):
        # run_variant seeds everything from the seed alone, so a row is the same in own9 and own11
        rows = {}
        for ps in ("own9", "own11"):
            cfg, splits = small_data(policy_set=ps, steps=60, test_eps=2)
            set_by_path(cfg, "experiment.test_episodes", 2); set_by_path(cfg, "experiment.val_episodes", 1)
            spec = {s.name: s for s in all_specs(cfg)}["NodeRanking"]
            r = run_variant(cfg, spec, 42, splits, train_steps=0, log=lambda *a, **k: None, show_progress=False)
            rows[ps] = {k: v for k, v in r.items() if "time" not in k and "sec" not in k}
        self.assertEqual(rows["own9"], rows["own11"])

    def test_the_eleven_policies(self):
        specs = all_specs(load_config(overrides={"experiment.policy_set": "own11"}))
        self.assertEqual([s.name for s in specs], OWN11)
        own = {s.name for s in specs if s.own_config}       # own published form
        self.assertEqual(own, set(OWN11[:8]))                      # the 8 baselines
        by = {s.name: s for s in specs}
        for name in OWN11[:8]:
            self.assertEqual(by[name].obs_profile, "basic", name)
            self.assertEqual(by[name].relief, "mobility" if name == "AlwaysMigrate" else "none", name)
        for name in OWN11[8:]:                                     # MAGARL and its ablations
            self.assertFalse(by[name].own_config, name)
            self.assertEqual((by[name].relief, by[name].obs_profile), ("all", "magarl"))
        for name in ("RL-IoT (PG, fixed attrs)", "Intell-Per-IoT (PG, typed attrs)",
                     "GAT+PPO+Masking+Reward", "Hybrid GAT+PPO+NodeRankingPrior"):
            self.assertEqual(by[name].reward_mode, "revenue_cost", name)
        self.assertEqual(by["Hybrid GAT+PPO+NodeRankingPrior"].prior_mode, "noderank")
        self.assertEqual(by[PROPOSED_NAME].prior_mode, "clpp")
        self.assertEqual(len(load_config().experiment.seeds), 42)


class LetterSetReproducesTheBase(unittest.TestCase):
    def letter15_digest(self):
        cfg, splits = small_data("letter15")
        test = splits["test"]
        specs = {s.name: s for s in all_specs(cfg)}
        h = hashlib.sha256()
        for name in ("NodeRanking", "Greedy", "AlwaysMigrate", "NeverMigrate", "Random"):
            env = make_env(cfg, specs[name], test, seed=30_017)
            rng = np.random.default_rng(17); pol = _heuristic_for(name, cfg)
            s, _ = evaluate(lambda o: pol(o, rng=rng), env, len(test))
            # auto_dropped_count is this build's new counter (always 0 here); the base lacks it
            h.update(json.dumps({k: round(float(v), 9) for k, v in sorted(s.items())
                                 if isinstance(v, (int, float)) and k != "auto_dropped_count"}).encode())
        env = make_env(cfg, specs[PROPOSED_NAME], test, seed=30_017); rng = np.random.default_rng(5)
        for e in range(len(test)):
            obs = env.reset(episode_index=e); done = False
            while not done:
                for k in ("node_features", "edge_attr", "service_features", "action_mask",
                          "heuristic_prior", "clpp_features"):
                    if k in obs:
                        h.update(np.round(np.asarray(obs[k], dtype=np.float64), 9).tobytes())
                obs, r, done, _ = env.step(int(rng.choice(np.flatnonzero(obs["action_mask"] > 0.5))))
                h.update(f"{round(r, 9)!r}".encode())
        return h.hexdigest()[:16]

    def test_letter15_replays_the_served_ratio_base_exactly(self):
        self.assertEqual(self.letter15_digest(), BASE_DIGEST)


class OwnConfiguration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.splits = small_data(fail=0.08)
        cls.specs = {s.name: s for s in all_specs(cls.cfg)}

    def run_rule(self, name, provisions=False):
        spec = self.specs[name]
        env = make_env(self.cfg, spec, self.splits["test"], seed=30_017, provisions=provisions)
        pol = _heuristic_for(name, self.cfg, own=True)
        rng = np.random.default_rng(1)
        s, _ = evaluate(lambda o: pol(o, rng=rng), env, len(self.splits["test"]))
        return env, s

    def test_baselines_run_without_son_and_without_re_offer(self):
        env, s = self.run_rule("NodeRanking")
        self.assertFalse(env._son_on)
        self.assertEqual(s["energy_saved_ratio"], 0.0)
        self.assertEqual(s["sleep_ratio"], 0.0)
        self.assertGreater(s["auto_dropped_count"], 0.0)            # failures happened
        self.assertEqual(s["handoff_success_rate"], 0.0)            # nothing is re-offered
        self.assertEqual(s["auto_dropped_count"], s["dropped_after_admission_count"])

    def test_always_migrate_re_offers_only_route_breaks(self):
        env = make_env(self.cfg, self.specs["AlwaysMigrate"], self.splits["test"], seed=1)
        self.assertEqual((env.relief, env._son_on), ("mobility", False))
        _, s = self.run_rule("AlwaysMigrate")
        self.assertGreater(s["auto_dropped_count"], 0.0)            # failure evictions are lost

    def test_magarl_keeps_its_provisions(self):
        env = make_env(self.cfg, self.specs[PROPOSED_NAME], self.splits["test"], seed=1)
        self.assertEqual((env.relief, env.obs_profile, env._son_on), ("all", "magarl", True))

    def test_provisions_view_gives_a_baseline_the_provisions_but_not_the_features(self):
        env = make_env(self.cfg, self.specs["NodeRanking"], self.splits["test"], seed=1, provisions=True)
        self.assertEqual((env.relief, env._son_on, env.obs_profile), ("all", True, "basic"))
        _, s = self.run_rule("NodeRanking", provisions=True)
        self.assertEqual(s["auto_dropped_count"], 0.0)

    def test_every_admitted_request_has_one_outcome_with_auto_drops(self):
        for name in ("NodeRanking", "Greedy", "AlwaysMigrate", "NeverMigrate"):
            _, s = self.run_rule(name)
            outcomes = (s["served_count"] + s["dropped_after_admission_count"]
                        + s["expired_after_admission_count"] + s["ongoing_at_end_count"])
            self.assertAlmostEqual(s["new_admitted_count"], outcomes, places=9, msg=name)

    def test_basic_observation_hides_magarl_columns(self):
        env = make_env(self.cfg, self.specs["GAT+PPO+Masking+Reward"], self.splits["test"], seed=1)
        obs = env.reset(episode_index=0)
        self.assertTrue((obs["node_features"][:, BASIC_ZERO_NODE] == 0).all())
        if obs["edge_attr"].size:
            self.assertTrue((obs["edge_attr"][:, BASIC_ZERO_EDGE] == 0).all())
        self.assertTrue((obs["service_features"][BASIC_ZERO_SERVICE] == 0).all())
        full = make_env(self.cfg, self.specs["GAT+DSAC"], self.splits["test"], seed=1).reset(episode_index=0)
        self.assertGreater(float(np.abs(full["node_features"][:, 11]).sum()), 0.0)   # MAGARL still sees route lifetime

    def test_lost_tasks_are_free_by_default_and_charged_when_switched_on(self):
        env = make_env(self.cfg, self.specs["NodeRanking"], self.splits["test"], seed=1)
        self.assertFalse(env._charge_lost)
        set_by_path(self.cfg, "own_config.charge_lost_evictions", True)
        try:
            env = make_env(self.cfg, self.specs["NodeRanking"], self.splits["test"], seed=1)
        finally:
            set_by_path(self.cfg, "own_config.charge_lost_evictions", False)
        self.assertTrue(env._charge_lost)
        pol = _heuristic_for("NodeRanking", self.cfg, own=True)
        charged = 0
        for e in range(len(self.splits["test"])):
            obs, done = env.reset(episode_index=e), False
            while not done:
                obs, r, done, info = env.step(pol(obs))
                charged += int(info.get("auto_dropped", 0.0) > 0)
        self.assertGreater(charged, 0)

    def test_never_migrate_keeps_its_rule_in_the_provisions_view(self):
        am_env, am = self.run_rule("AlwaysMigrate", provisions=True)
        nm_env, nm = self.run_rule("NeverMigrate", provisions=True)
        self.assertGreater(nm["handoff_offered_count"], 0.0)        # tasks are re-offered to it ...
        self.assertEqual(nm["handoff_reallocated_count"], 0.0)      # ... and it never re-places them
        self.assertEqual(nm["handoff_success_rate"], 0.0)
        self.assertGreater(am["handoff_reallocated_count"], 0.0)
        obs = nm_env.reset(episode_index=0)
        self.assertEqual(float(obs["service_features"][7]), 0.0)    # the learned view still lacks it

    def test_published_rules_map_only_to_a_node_that_can_hold_the_request(self):
        for name in ("NodeRanking", "Greedy"):
            env = make_env(self.cfg, self.specs[name], self.splits["test"], seed=1)
            pol = _heuristic_for(name, self.cfg, own=True)
            for e in range(len(self.splits["test"])):
                obs, done = env.reset(episode_index=e), False
                while not done:
                    a = pol(obs)
                    if a < env.n:
                        self.assertGreaterEqual(float(obs["node_features"][a, 0]),
                                                float(obs["service_features"][0]), name)
                    obs, _, done, _ = env.step(a)

    def test_own_config_off_keeps_the_policy_and_gives_the_provisions(self):
        set_by_path(self.cfg, "own_config.enabled", False)
        try:
            env = make_env(self.cfg, self.specs["NodeRanking"], self.splits["test"], seed=1)
            self.assertEqual((env.relief, env._son_on, env.obs_profile), ("all", True, "basic"))
        finally:
            set_by_path(self.cfg, "own_config.enabled", True)


class PublishedForms(unittest.TestCase):
    def graph(self, n=12, seed=0):
        rng = np.random.default_rng(seed)
        ei = sorted({(i, j) for i in range(n) for j in rng.choice(n, 3, replace=False) if i != j}
                    | {(j, i) for i in range(n) for j in rng.choice(n, 3, replace=False) if i != j})
        ei = np.array(ei).T
        ea = rng.random((ei.shape[1], 4)).astype(np.float32)
        x = rng.random((n, 13)).astype(np.float32)
        return x, ei, ea

    def obs(self, x, ei, ea, valid):
        mask = np.zeros(x.shape[0] + 1, dtype=np.float32); mask[valid] = 1; mask[-1] = 1
        return {"node_features": x, "edge_index": ei, "edge_attr": ea,
                "service_features": np.zeros(15, dtype=np.float32), "action_mask": mask}

    def test_noderank_and_greedy_pick_their_published_score_and_ignore_lifetime(self):
        x, ei, ea = self.graph()
        valid = [0, 2, 5, 7, 9]
        o = self.obs(x, ei, ea, valid)
        nr = noderank(x, ei, ea); gr = resource_bandwidth_product(x, ei, ea)
        self.assertEqual(PUBLISHED["NodeRanking"](o), valid[int(np.argmax(nr[valid]))])
        self.assertEqual(PUBLISHED["Greedy"](o), valid[int(np.argmax(gr[valid]))])
        x2 = x.copy(); x2[:, 11] = np.random.default_rng(3).random(x.shape[0])   # route lifetime
        ea2 = ea.copy(); ea2[:, 3] = 1.0 - ea2[:, 3]                               # link lifetime
        o2 = self.obs(x2, ei, ea2, valid)
        self.assertEqual(PUBLISHED["NodeRanking"](o2), PUBLISHED["NodeRanking"](o))
        self.assertEqual(PUBLISHED["Greedy"](o2), PUBLISHED["Greedy"](o))

    def test_hybrid_prior_is_noderank_not_clpp(self):
        cfg, splits = small_data(steps=60, test_eps=1)
        spec = {s.name: s for s in all_specs(cfg)}["Hybrid GAT+PPO+NodeRankingPrior"]
        env = make_env(cfg, spec, splits["test"], seed=1)
        obs = env.reset(episode_index=0)
        valid = obs["action_mask"][: env.n] > 0.5
        if valid.sum() >= 2:
            nr = noderank(env._node_features(), env.edge_index, env.edge_attr)[valid]
            expect = (nr - nr.min()) / max(nr.max() - nr.min(), 1e-9)
            np.testing.assert_allclose(obs["heuristic_prior"][: env.n][valid], expect, atol=1e-6)

    def test_policy_gradient_baselines_read_only_their_attribute_matrix(self):
        cfg, splits = small_data(steps=60, test_eps=1)
        specs = {s.name: s for s in all_specs(cfg)}
        for name, fixed in (("RL-IoT (PG, fixed attrs)", True), ("Intell-Per-IoT (PG, typed attrs)", False)):
            env = make_env(cfg, specs[name], splits["test"], seed=1)
            agent = make_agent(cfg, specs[name], torch.device("cpu"))
            self.assertEqual(agent.net[0].in_features, 4, name)
            obs = env.reset(episode_index=0)
            m = agent._matrix(obs).numpy()
            self.assertEqual(m.shape, (env.n, 4))
            attrs = topology_attributes(obs["node_features"], obs["edge_index"], obs["edge_attr"])
            names = RL_IOT_SET if fixed else CAO_SETS[agent._cao_class(obs["service_features"])]
            self.assertEqual(len(names), 4)
            self.assertTrue(set(names) <= set(attrs))
            obs2 = dict(obs); svc = obs["service_features"].copy(); svc[5:] = 0.77   # non-class columns
            obs2["service_features"] = svc
            np.testing.assert_allclose(agent._matrix(obs2).numpy(), m)

    def test_cao_classes(self):
        cfg = load_config()
        spec = {s.name: s for s in all_specs(cfg)}["Intell-Per-IoT (PG, typed attrs)"]
        agent = make_agent(cfg, spec, torch.device("cpu"))
        svc = np.zeros(15, dtype=np.float32)
        svc[:3] = 0.5; self.assertEqual(agent._cao_class(svc), "high_resource")
        svc[:3] = 0.1; svc[3] = 0.2; self.assertEqual(agent._cao_class(svc), "low_delay")
        svc[3] = 0.8; svc[4] = 0.4; self.assertEqual(agent._cao_class(svc), "multi_connectivity")
        svc[4] = 0.1; self.assertEqual(agent._cao_class(svc), "other")


class SecondView(unittest.TestCase):
    def test_run_variant_writes_the_provisions_columns(self):
        cfg, splits = small_data(steps=60, test_eps=2)
        set_by_path(cfg, "experiment.test_episodes", 2); set_by_path(cfg, "experiment.val_episodes", 1)
        spec = {s.name: s for s in all_specs(cfg)}["NodeRanking"]
        row = run_variant(cfg, spec, 42, splits, train_steps=0, log=lambda *a, **k: None,
                          show_progress=False)
        self.assertIn("prov_reward_mean", row)
        self.assertIn("prov_energy_saved_ratio", row)
        self.assertEqual(row["test_energy_saved_ratio"], 0.0)       # own configuration: no SON
        self.assertTrue(row["own_config"])


if __name__ == "__main__":
    unittest.main()
