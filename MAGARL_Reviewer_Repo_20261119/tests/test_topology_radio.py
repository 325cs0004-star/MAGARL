from __future__ import annotations

import unittest

import numpy as np

from config import load_config, set_by_path
from env.topology import (
    MobilityAwareTopology,
    adjacency_lists,
    widest_shortest_paths,
)


def configured(**overrides):
    cfg = load_config()
    defaults = {
        "topology.radio_model": "log_distance",
        "topology.shadowing_std_db": 0.0,
        "topology.max_neighbors": 0,
        "topology.link_margin_m": 0.0,
        "topology.static_static_range_m": 1000.0,
        "topology.mobile_static_range_m": 1000.0,
        "topology.mobile_mobile_range_m": 1000.0,
        "topology.min_snr_db": -100.0,
    }
    defaults.update(overrides)
    for key, value in defaults.items():
        set_by_path(cfg, key, value)
    return cfg


class LogDistanceRadioTests(unittest.TestCase):
    def test_friis_reference_loss_at_one_metre(self):
        topo = MobilityAwareTopology(configured(), np.random.default_rng(1))
        self.assertAlmostEqual(topo.reference_path_loss_db, 40.05, places=1)

    def test_quality_degrades_monotonically_with_distance(self):
        topo = MobilityAwareTopology(configured(), np.random.default_rng(2))
        topo.reset_pairs(3, np.random.default_rng(3))
        positions = np.array([[0.0, 0.0], [10.0, 0.0], [100.0, 0.0]])
        edges, attrs = topo.build(
            positions,
            np.zeros_like(positions),
            np.zeros(3, dtype=bool),
            np.zeros(3, dtype=bool),
        )
        row = {(int(s), int(d)): i for i, (s, d) in enumerate(edges.T)}
        near, far = row[(0, 1)], row[(0, 2)]
        self.assertGreater(attrs[near, 0], attrs[far, 0])
        self.assertLess(attrs[near, 1], attrs[far, 1])
        self.assertLess(attrs[near, 2], attrs[far, 2])
        self.assertLess(topo.last_path_loss_db[near], topo.last_path_loss_db[far])
        self.assertGreater(topo.last_snr_db[near], topo.last_snr_db[far])

    def test_shadowing_is_symmetric_and_reproducible(self):
        cfg = configured(**{"topology.shadowing_std_db": 6.0})
        a = MobilityAwareTopology(cfg, np.random.default_rng(10))
        b = MobilityAwareTopology(cfg, np.random.default_rng(10))
        a.reset_pairs(12, np.random.default_rng(11))
        b.reset_pairs(12, np.random.default_rng(11))
        np.testing.assert_allclose(a._pair_shadow_db, a._pair_shadow_db.T)
        np.testing.assert_allclose(a._pair_shadow_db, b._pair_shadow_db)
        np.testing.assert_allclose(np.diag(a._pair_shadow_db), 0.0)

    def test_path_success_multiplies_link_success(self):
        edge_index = np.array([[0, 1], [1, 2]], dtype=np.int64)
        edge_attr = np.array([
            [1.0, 0.1, 0.10, 1.0],
            [1.0, 0.1, 0.20, 1.0],
        ], dtype=np.float32)
        adj = adjacency_lists(edge_index, edge_attr, 3)
        latency, _, hops, success = widest_shortest_paths(0, adj, edge_attr, 0.5, 3)
        self.assertAlmostEqual(latency[2], 0.2, places=6)
        self.assertEqual(hops[2], 2.0)
        self.assertAlmostEqual(success[2], 0.9 * 0.8, places=6)

    def test_legacy_mode_keeps_original_distance_curves(self):
        cfg = configured(**{
            "topology.radio_model": "legacy",
            "topology.static_static_range_m": 200.0,
        })
        topo = MobilityAwareTopology(cfg, np.random.default_rng(4))
        positions = np.array([[0.0, 0.0], [100.0, 0.0]])
        edges, attrs = topo.build(
            positions,
            np.zeros_like(positions),
            np.zeros(2, dtype=bool),
            np.zeros(2, dtype=bool),
        )
        row = np.flatnonzero((edges[0] == 0) & (edges[1] == 1))[0]
        self.assertAlmostEqual(attrs[row, 0], 1.0 - 0.5 * 0.5, places=6)
        self.assertAlmostEqual(attrs[row, 1], 0.010 + 0.140 * 0.5, places=6)
        self.assertAlmostEqual(attrs[row, 2], 0.25 * 0.5**2, places=6)

    def test_empty_graph_preserves_edge_shape(self):
        cfg = configured(**{
            "topology.static_static_range_m": 10.0,
            "topology.mobile_static_range_m": 10.0,
            "topology.mobile_mobile_range_m": 10.0,
        })
        topo = MobilityAwareTopology(cfg, np.random.default_rng(5))
        positions = np.array([[0.0, 0.0], [100.0, 0.0]])
        edges, attrs = topo.build(
            positions,
            np.zeros_like(positions),
            np.zeros(2, dtype=bool),
            np.zeros(2, dtype=bool),
        )
        self.assertEqual(edges.shape, (2, 0))
        self.assertEqual(attrs.shape, (0, 4))


if __name__ == "__main__":
    unittest.main()
