"""Regression tests for arbitrary line angles and the discrete action encoding."""
from itertools import product
import unittest

import numpy as np
from shapely.geometry import Polygon, box

from cut_demo import example
from environment import BlockDecompositionEnv
from evaluate import audit_partition, candidates, valid_cut
from geometry import cut_polygon, get_model_vertices, is_quadrilateral, normalize_cut_angles, triangulate_polygon


class ObliqueCutTests(unittest.TestCase):
    def test_diagonal_solves_rotated_l_in_one_step(self):
        shape, vertex = example()
        for corner, angle in product(get_model_vertices(shape), (0, 90)):
            parts = cut_polygon(shape, corner, angle)
            self.assertFalse(len(parts) == 2 and all(map(is_quadrilateral, parts)))
        for angle in (45, 135, 225):
            parts = cut_polygon(shape, vertex, angle)
            self.assertEqual(len(parts), 2)
            self.assertTrue(all(map(is_quadrilateral, parts)))
            self.assertTrue(audit_partition(shape, parts, 1e-8)[2])

    def test_arbitrary_angle_and_boundary_cases(self):
        shape = box(10, 20, 15, 24)
        parts = cut_polygon(shape, (10, 20), 23)
        self.assertEqual(len(parts), 2)
        self.assertTrue(audit_partition(shape, parts, 1e-8)[2])
        self.assertEqual(len(cut_polygon(shape, (10, 20), 0)), 1)
        self.assertEqual(len(cut_polygon(shape, (10, 20), 135)), 1)
        with self.assertRaises(ValueError):
            cut_polygon(shape, (13, 22), 23)
        with self.assertRaises(ValueError):
            normalize_cut_angles((0, 45, 225))
        with self.assertRaises(ValueError):
            normalize_cut_angles((0, float("nan")))

    def test_env_and_evaluation_share_configured_action_order(self):
        shape, vertex = example()
        angles = (0, 90, 135, 45)
        env = BlockDecompositionEnv(action_angles=angles)
        state = env.reset(shape)
        index = int(np.flatnonzero(np.all(state["tri_vertices"] == vertex, axis=1))[0])
        self.assertIn((index, 3), candidates(state, angles))
        self.assertTrue(valid_cut(state, (index, 3), angles))
        with self.assertRaises(ValueError):
            env.step(index, 4)
        _, _, done, info = env.step(index, 3)
        self.assertTrue(done and info["success"])
        self.assertEqual(info["angle_degrees"], 45)
        self.assertEqual(env.compute_episode_metrics()["n_quads"], 2)

    def test_refinement_is_bounded_after_nearly_collinear_cuts(self):
        y = float(np.nextafter(7.0, 0.0))
        shape = Polygon([(0, y), (3, y), (3, 8), (1, 8), (1, 7)])
        vertices, triangles = triangulate_polygon(shape)
        self.assertLessEqual(len(vertices), 18 * len(get_model_vertices(shape)) + 1)
        self.assertLess(len(triangles), 250)


if __name__ == "__main__":
    unittest.main()
