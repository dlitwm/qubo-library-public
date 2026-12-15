import unittest

from qubo_library.visualize.visualize import (
    _normalize_instance_metric,
    _normalize_instance_plot_data,
    _relative_to_best_plot_data,
)


class TestPerInstancePlotNormalization(unittest.TestCase):

    def test_normalizes_solver_values_including_bounds_per_instance(self):
        pairs_per_solver = [
            [(0, 0.1, 10.0), (0, 0.1, 20.0), (1, 0.6, 5.0)],
            [(0, 0.2, 15.0), (1, 0.7, 5.0)],
        ]
        pair_instance_values = [
            {0: [10.0, 20.0], 1: [5.0]},
            {0: [15.0], 1: [5.0]},
        ]
        pairs_infeasible = [(1, 0.8, 10.0)]
        bounds_by_pair = {"gurobi": {0: 5.0}}

        normalized, instance_values, infeasible, bounds = _normalize_instance_plot_data(
            pairs_per_solver,
            pair_instance_values,
            pairs_infeasible,
            bounds_by_pair,
        )

        self.assertAlmostEqual(normalized[0][0][2], 1 / 3)
        self.assertEqual(normalized[0][1][2], 1.0)
        self.assertEqual(normalized[1][0][2], 2 / 3)
        self.assertEqual(normalized[0][2][2], 0.0)
        self.assertEqual(infeasible[0][2], 1.0)
        self.assertEqual(bounds["gurobi"][0], 0.0)
        self.assertEqual(instance_values[0][0], [1 / 3, 1.0])

    def test_constant_instance_metric_maps_to_midpoint(self):
        self.assertEqual(_normalize_instance_metric(7.0, (7.0, 7.0)), 0.5)

    def test_relative_values_use_best_feasible_observation_not_bounds(self):
        points = [[(0, 0.1, 80.0), (0, 0.1, 90.0)], [(0, 0.2, 100.0)]]
        instance_values = [{0: [80.0, 90.0]}, {0: [100.0]}]
        result = _relative_to_best_plot_data(
            points, instance_values, [(0, 0.3, 110.0)], {"bound": {0: 120.0}}
        )
        self.assertEqual([p[2] for p in result[0][0]], [80.0, 90.0])
        self.assertEqual(result[0][1][0][2], 100.0)
        self.assertEqual(result[1][0][0], [80.0, 90.0])
        self.assertEqual(result[2][0][2], 110.0)
        self.assertEqual(result[3]["bound"][0], 120.0)

    def test_relative_values_reject_nonpositive_or_missing_reference(self):
        with self.assertRaisesRegex(ValueError, "must be positive"):
            _relative_to_best_plot_data([[(0, 0.1, 0)]], [{0: [0]}], [], {})
        with self.assertRaisesRegex(ValueError, "No feasible reference"):
            _relative_to_best_plot_data([[]], [{}], [(0, 0.1, 1)], {})


if __name__ == "__main__":
    unittest.main()
