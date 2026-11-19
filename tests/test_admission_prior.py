"""Enhancements of 30 Sep 2026: E1 (MAGARL-Lite, no GRU) and E2 (reward-consistent admission bias
on the reject logit), their registry switch, and the CLPP+Admission rule. The default registry
stays the 25 Sep package's 15 policies."""
import copy
import unittest

import numpy as np
import torch

from config import load_config, set_by_path
from data.episodes import EpisodeBuilder
from evaluation.registry import (ADM_NAME, CLPP_ADM_RULE, LITE_ADM_NAME, LITE_NAME, PROPOSED_NAME,
                                 all_specs)
from evaluation.runner import _heuristic_for, make_agent, make_env
from models.clpp import AdmissionPrior, CLPPActorBackbone
from models.core import collate, encode_obs

torch.set_num_threads(1)


def fixture(n=16, enhanced=True, steps=80, fail=0.05, **over):
    cfg = load_config(overrides={"experiment.policy_set": "letter15"})   # the base's 15 rows
    for k, v in {"env.max_steps": steps, "network.area_size_m": 300.0, "model.hidden_dim": 16,
                 "model.gat_heads": 2, "model.gat_layers": 1, "model.dropout": 0.0,
                 "dsac.min_replay_size": 4, "dsac.batch_size": 4, "dsac.replay_size": 32,
                 "failure.node_failure_prob": fail, "model.enhanced_variants": enhanced, **over}.items():
        set_by_path(cfg, k, v)
    ep = EpisodeBuilder(cfg, "train", 7).build(0, "uniform", "uniform", n)
    return cfg, ep


def spec_named(cfg, name):
    return next(s for s in all_specs(cfg) if s.name == name)


def obs_tensors(env_obs):
    return collate([encode_obs(env_obs, 4)], torch.device("cpu"))


def one_host(delta=0.0, handoff=False, q=0.5, let=1.0, delay=0.1, loss=0.05, cpu=0.1):
    """A single feasible host with chosen shortfall and route; returns tensors for AdmissionPrior."""
    f = torch.zeros(1, 1, 10, dtype=torch.float64)
    f[0, 0, 4], f[0, 0, 5], f[0, 0, 6], f[0, 0, 7], f[0, 0, 8], f[0, 0, 9] = 0.5, let, delay / 2, delay / 2, delta, loss
    s = torch.zeros(1, 15, dtype=torch.float64)
    s[0, 0], s[0, 5], s[0, 7], s[0, 11] = cpu, q, 1.0 if handoff else 0.0, 10 / 30
    x = torch.zeros(1, 1, 13, dtype=torch.float64)
    x[0, 0, 4] = 0.9                                     # reliability > 0: not failed
    return {"clpp_features": f, "service_features": s, "node_features": x,
            "action_mask": torch.tensor([[1.0, 1.0]], dtype=torch.float64)}


class RegistryTests(unittest.TestCase):
    def test_default_is_the_25_sep_package(self):
        cfg, _ = fixture(enhanced=False)
        specs = all_specs(cfg)
        self.assertEqual(len(specs), 15)
        self.assertEqual([s.name for s in specs if s.prior_mode == "clpp"], [PROPOSED_NAME])

    def test_enhanced_rows(self):
        cfg, _ = fixture()
        s = {x.name: x for x in all_specs(cfg)}
        self.assertEqual(len(s), 19)
        self.assertFalse(s[LITE_NAME].temporal)
        self.assertTrue(s[ADM_NAME].temporal and s[ADM_NAME].admission)
        self.assertTrue(s[LITE_ADM_NAME].admission and not s[LITE_ADM_NAME].temporal)
        self.assertEqual(sum(x.proposed for x in s.values()), 1)          # one proposed row for the tests
        self.assertEqual(s[CLPP_ADM_RULE].family, "heuristic")


class AdmissionBiasTests(unittest.TestCase):
    def setUp(self):
        self.cfg, _ = fixture()
        self.prior = AdmissionPrior(self.cfg)

    def test_sign_follows_the_break_even(self):
        self.assertLess(float(self.prior(one_host(delta=0.0))[0]), 0.0)     # room: place
        self.assertGreater(float(self.prior(one_host(delta=0.6))[0]), 0.0)  # 8 x 0.6 overload: refuse

    def test_break_even_is_where_placing_equals_refusing(self):
        a, ar = self.prior.host_values(one_host(delta=0.0))
        theta = float((a[0, 0] - ar[0]) / float(self.cfg.reward.overload))
        near = [float(self.prior(one_host(delta=theta + d))[0]) for d in (-0.01, 0.01)]
        self.assertLess(near[0], 0.0)
        self.assertGreater(near[1], 0.0)
        self.assertTrue(0.2 < theta < 0.6, theta)

    def test_a_handoff_is_kept_more_readily(self):
        new = float(self.prior(one_host(delta=0.45, q=0.9))[0])
        ho = float(self.prior(one_host(delta=0.45, q=0.9, handoff=True))[0])
        self.assertLess(ho, new)

    def test_nothing_feasible_means_no_bias(self):
        t = one_host(delta=0.0)
        t["action_mask"] = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
        self.assertEqual(float(self.prior(t)[0]), 0.0)

    def test_weights_come_from_the_reward(self):
        cfg, _ = fixture(**{"reward.overload": 2.0})
        low = float(AdmissionPrior(cfg)(one_host(delta=0.6))[0])
        self.assertLess(low, float(self.prior(one_host(delta=0.6))[0]))

    def test_estimate_tracks_the_simulators_placement_reward(self):
        """A_h against the environment's own reward for placing on h (copies of the env)."""
        cfg, ep = fixture(steps=120)
        spec = spec_named(cfg, ADM_NAME)
        env = make_env(cfg, spec, [ep], 0)
        obs = env.reset()
        est, true, rej_est, rej_true = [], [], [], []
        from baselines.heuristics import NodeRankingAllocator
        pol = NodeRankingAllocator()
        for _ in range(100):
            if env.has_request:
                mask = env.action_mask()
                hosts = np.flatnonzero(mask[: env.n] > 0.5)[:6]
                if hosts.size:
                    a, ar = self.prior.host_values(obs_tensors(obs))
                    for h in hosts:
                        r, _ = copy.deepcopy(env)._apply_action(int(h), mask)
                        est.append(float(a[0, h])); true.append(r)
                    rej_est.append(float(ar[0]))
                    rej_true.append(copy.deepcopy(env)._apply_action(env.reject_action, mask)[0])
            obs, _, done, _ = env.step(pol(obs))
            if done:
                break
        est, true = np.array(est), np.array(true)
        self.assertGreater(len(est), 30)
        self.assertGreater(np.corrcoef(est, true)[0, 1], 0.95)
        self.assertLess(np.mean(np.abs(est - true)), 0.6)
        np.testing.assert_allclose(rej_est, rej_true, atol=1e-9)    # refusing is exact


class ActorTests(unittest.TestCase):
    def test_bias_moves_only_the_reject_logit(self):
        cfg, ep = fixture()
        spec = spec_named(cfg, LITE_ADM_NAME)
        env = make_env(cfg, spec, [ep], 0)
        batch = obs_tensors(env.reset())
        torch.manual_seed(0)
        actor = CLPPActorBackbone(cfg, 13, 15, 4, spec).eval()
        with torch.no_grad():
            with_bias = actor.logits(batch)
            saved, actor.admission = actor.admission, None
            without = actor.logits(batch)
            actor.admission = saved
            bias = saved(batch)
        torch.testing.assert_close(with_bias[..., :-1], without[..., :-1])
        torch.testing.assert_close(with_bias[..., -1] - without[..., -1], bias.to(with_bias.dtype))

    def test_critics_and_lite_have_no_gru_or_bias(self):
        cfg, _ = fixture()
        agent = make_agent(cfg, spec_named(cfg, LITE_ADM_NAME), torch.device("cpu"))
        self.assertIsNone(agent.actor.temporal)
        self.assertIsNotNone(agent.actor.admission)
        for q in (agent.q1, agent.q2):
            self.assertFalse(hasattr(q, "admission"))

    def test_every_variant_learns_one_step(self):
        cfg, ep = fixture(steps=30)
        for name in (LITE_NAME, ADM_NAME, LITE_ADM_NAME):
            spec = spec_named(cfg, name)
            env = make_env(cfg, spec, [ep], 0)
            agent = make_agent(cfg, spec, torch.device("cpu"))
            agent.learn(env, 12)
            self.assertTrue(all(np.isfinite(v) for v in agent.update().values()), name)


class RuleTests(unittest.TestCase):
    def test_rule_refuses_exactly_when_the_bias_says_so(self):
        cfg, ep = fixture(steps=100)
        rule = _heuristic_for(CLPP_ADM_RULE, cfg)
        env = make_env(cfg, spec_named(cfg, CLPP_ADM_RULE), [ep], 0)
        obs, prior, refused = env.reset(), AdmissionPrior(cfg), 0
        for _ in range(90):
            a = rule(obs)
            if env.has_request and (obs["action_mask"][:-1] > 0.5).any():
                b = float(prior(obs_tensors(obs))[0])
                self.assertEqual(a == env.reject_action, b > 0.0)
                refused += int(b > 0.0)
            obs, _, done, _ = env.step(a)
            if done:
                break
        self.assertGreater(refused, 0)


if __name__ == "__main__":
    unittest.main()
