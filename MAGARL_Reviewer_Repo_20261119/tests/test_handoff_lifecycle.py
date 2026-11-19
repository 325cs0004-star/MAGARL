"""Regression tests for the optional handoff lifecycle fixes."""
from __future__ import annotations

import unittest

import numpy as np

from config import load_config, set_by_path
from data.episodes import EpisodeSpec, RequestSpec
from env.iot_env import EpisodeIoTEnv


def failure_episode(arrivals, *, fix_handoff_lifecycle):
    """One request reaches node 0 and node 1 fails after hosting it."""
    cfg = load_config()
    set_by_path(cfg, "env.fix_handoff_lifecycle", fix_handoff_lifecycle)
    set_by_path(cfg, "failure.max_failed_fraction", 0.5)
    set_by_path(cfg, "sleep.enabled", False)

    request = RequestSpec(
        cpu=0.05, storage=0.05, bw=0.05, delay_req=0.5, conn_req=0.0,
        priority=0.5, duration=3, source=0, traffic_class="low",
    )
    episode = EpisodeSpec(
        episode_id=0, split="test", family="geometric", placement="uniform",
        num_nodes=2, seed=17, positions=np.array([[100.0, 100.0], [110.0, 100.0]]),
        is_mobile=np.zeros(2, dtype=bool), patterns=["static", "static"],
        speeds=np.zeros(2), headings=np.zeros(2), cap_cpu=np.ones(2),
        cap_storage=np.ones(2), proc_delay=np.full(2, 0.02), energy=np.ones(2),
        reliability=np.ones(2), requests=[request] * len(arrivals),
        arrivals=np.array(arrivals, dtype=bool), failures={0: [1]},
    )
    return EpisodeIoTEnv(cfg, [episode])


class HandoffLifecycleTests(unittest.TestCase):
    def test_last_queued_handoff_is_offered_on_quiet_step(self):
        env = failure_episode([True, False, False], fix_handoff_lifecycle=True)
        obs, _, done, info = env.step(1)
        self.assertFalse(done)
        self.assertEqual(info["accepted"], 1.0)
        self.assertTrue(env.failed[1])
        self.assertTrue(env.request.is_handoff)
        self.assertFalse(env.handoff_queue)
        self.assertTrue(env.has_request)
        self.assertEqual(obs["action_mask"][0], 1.0)
        self.assertEqual(env.episode_summary()["handoff_request_count"], 1.0)

        _, _, _, info = env.step(0)
        self.assertEqual(info["handoff_success"], 1.0)
        self.assertEqual(info["idle_step"], 0.0)
        self.assertEqual(env.episode_summary()["handoff_request_count"], 1.0)

    def test_failure_clears_evicted_tasks_host(self):
        env = failure_episode([True, False], fix_handoff_lifecycle=True)
        _, _, _, info = env.step(1)
        self.assertEqual(info["accepted"], 1.0)
        self.assertTrue(env.failed[1])
        self.assertTrue(env.request.is_handoff)
        task = env.request.task
        self.assertIsNotNone(task)
        self.assertIs(env.tasks[task.tid], task)
        self.assertEqual(task.node, -1)
        self.assertEqual(env.cpu[1], 0.0)
        self.assertEqual(env.storage[1], 0.0)

    def test_terminal_failure_does_not_count_unoffered_handoff(self):
        env = failure_episode([True], fix_handoff_lifecycle=True)
        _, _, done, info = env.step(1)
        self.assertTrue(done)
        self.assertEqual(info["accepted"], 1.0)
        self.assertTrue(env.failed[1])
        self.assertEqual(env.episode_summary()["handoff_request_count"], 0.0)

    def test_legacy_mode_preserves_quiet_step_and_terminal_accounting(self):
        env = failure_episode([True, False], fix_handoff_lifecycle=False)
        _, _, _, info = env.step(1)
        self.assertEqual(info["accepted"], 1.0)
        self.assertTrue(env.request.is_handoff)
        self.assertEqual(env.request.task.node, 1)
        self.assertFalse(env.has_request)
        _, _, _, info = env.step(0)
        self.assertEqual(info["idle_step"], 1.0)
        self.assertEqual(info["handoff_success"], 0.0)

        env = failure_episode([True], fix_handoff_lifecycle=False)
        _, _, done, info = env.step(1)
        self.assertTrue(done)
        self.assertEqual(info["accepted"], 1.0)
        self.assertEqual(env.episode_summary()["handoff_request_count"], 1.0)


if __name__ == "__main__":
    unittest.main()
