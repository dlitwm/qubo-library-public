import ast
import os
import tempfile
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from qubo_library.enums.problemnames import ProblemName
from qubo_library.visualize.visualize import (
    _extract_best_bound_from_log,
    visualize_library_results,
    visualize_library_results_on_axis,
)


class TestGurobiBounds(unittest.TestCase):
    def test_prefers_final_bound_over_last_progress_bound(self):
        progress = (
            " Expl Unexpl | Obj Depth IntInf | Incumbent BestBd Gap | It/Node Time\n"
            " 0 0 6.1 0 1 8.0 6.1 23% 1.0 25s\n"
            "Explored 1 nodes\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "gurobi.log")
            with open(path, "w", encoding="utf-8") as log:
                log.write(progress)
                log.write("Best objective 8.0, best bound 6.12212e+00, gap 23%\n")
            self.assertEqual(
                _extract_best_bound_from_log(directory + os.sep, "gurobi.log"), 6.12212
            )

    def test_uses_progress_bound_if_final_summary_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "gurobi.log")
            with open(path, "w", encoding="utf-8") as log:
                log.write(
                    " Expl Unexpl | Obj Depth IntInf | Incumbent BestBd Gap | It/Node Time\n"
                    " 0 0 6.1 0 1 8.0 6.1 23% 1.0 25s\n"
                )
            self.assertEqual(
                _extract_best_bound_from_log(directory + os.sep, "gurobi.log"), 6.1
            )


class TestInstanceAxis(unittest.TestCase):
    def setUp(self):
        self.pair = str(("solver", "model"))
        self.keys = [str((50, 0)), str((50, 1)), str((80, 0))]
        self.library = {
            key: {
                self.pair: {
                    "has_solution": [True],
                    "feasible": [True],
                    "values": {0: index + 1},
                }
            }
            for index, key in enumerate(self.keys)
        }
        self.information = {
            "solver_model_combinations": [self.pair],
            "solvers": {"solver": "solver"},
            "num_reruns_qubo": 1,
        }

    def tearDown(self):
        plt.close("all")

    def _render(self, on_axis, **kwargs):
        fig, ax = plt.subplots()
        with patch(
            "qubo_library.visualize.visualize.read_library_return_solutions",
            return_value=(self.library, self.information),
        ):
            if on_axis:
                stats = visualize_library_results_on_axis(
                    ProblemName.MAXIMUMCUTPROBLEM, 1, ax, **kwargs
                )
                self.assertEqual(stats["points_per_pair"][self.pair], 3)
            else:
                with patch("matplotlib.pyplot.close"):
                    visualize_library_results(
                        ProblemName.MAXIMUMCUTPROBLEM,
                        1,
                        save_figure=False,
                        show_figure=False,
                        **kwargs
                    )
        return fig, ax

    def test_grouped_ticks_preserve_points_and_use_group_boundaries(self):
        for on_axis in (False, True):
            with self.subTest(on_axis=on_axis):
                _, ax = self._render(
                    on_axis, instance_group_by=lambda key: ast.literal_eval(key)[0]
                )
                self.assertEqual(
                    [t.get_text() for t in ax.get_xticklabels()], ["50", "80"]
                )
                self.assertAlmostEqual(ax.get_xticks()[0], 1 / 3)
                self.assertAlmostEqual(ax.get_xticks()[1], 5 / 6)
                self.assertEqual(len(ax.collections[0].get_offsets()), 3)
                self.assertEqual(len(ax.lines), 1)
                self.assertAlmostEqual(ax.lines[0].get_xdata()[0], 2 / 3)

    def test_label_limit_and_default_preserve_all_points(self):
        for on_axis in (False, True):
            with self.subTest(on_axis=on_axis):
                _, ax = self._render(on_axis, max_x_ticks=2)
                self.assertEqual(
                    [t.get_text() for t in ax.get_xticklabels()], self.keys[:2]
                )
                self.assertEqual(len(ax.collections[0].get_offsets()), 3)
                self.assertEqual(len(ax.lines), 2)
                _, default_ax = self._render(on_axis)
                self.assertEqual(
                    [t.get_text() for t in default_ax.get_xticklabels()], self.keys
                )
                self.assertEqual(len(default_ax.lines), 2)

    def test_invalid_tick_limit_raises(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            self._render(True, max_x_ticks=0)

    def test_relative_option_applies_to_both_plot_functions(self):
        for on_axis in (False, True):
            with self.subTest(on_axis=on_axis):
                _, ax = self._render(on_axis, relative_to_best=True)
                self.assertEqual(
                    list(ax.collections[0].get_offsets()[:, 1]), [100, 100, 100]
                )
                with self.assertRaisesRegex(ValueError, "cannot both"):
                    self._render(on_axis, normalize=True, relative_to_best=True)

    def test_unreached_target_is_not_plotted_as_negative_time(self):
        for index, key in enumerate(self.keys):
            self.library[key][self.pair]["@target"] = {0: -1 if index == 1 else 2.0}
        for on_axis in (False, True):
            with self.subTest(on_axis=on_axis):
                fig, ax = plt.subplots()
                with (
                    patch(
                        "qubo_library.visualize.visualize.read_library_return_solutions",
                        return_value=(self.library, self.information),
                    ),
                    patch("qubo_library.visualize.visualize._inject_gurobi_at_metrics"),
                    patch("matplotlib.pyplot.close"),
                ):
                    if on_axis:
                        stats = visualize_library_results_on_axis(
                            ProblemName.MAXIMUMCUTPROBLEM,
                            1,
                            ax,
                            y={self.pair: "@target"},
                        )
                        self.assertEqual(stats["points_per_pair"][self.pair], 2)
                    else:
                        visualize_library_results(
                            ProblemName.MAXIMUMCUTPROBLEM,
                            1,
                            y={self.pair: "@target"},
                            save_figure=False,
                            show_figure=False,
                        )
                    self.assertEqual(len(ax.collections[0].get_offsets()), 2)

    def test_preloaded_results_do_not_reload_library(self):
        plt.figure()
        with patch(
            "qubo_library.visualize.visualize.read_library_return_solutions",
            side_effect=AssertionError("library should not be reloaded"),
        ):
            visualize_library_results(
                ProblemName.MAXIMUMCUTPROBLEM,
                1,
                save_figure=False,
                show_figure=False,
                loaded_results=(self.library, self.information),
            )

    def test_lower_left_legend_keeps_all_instances_visible(self):
        for on_axis in (False, True):
            with self.subTest(on_axis=on_axis):
                fig, ax = self._render(on_axis, legend_position="lower_left")
                fig.canvas.draw()
                legend = ax.get_legend()
                renderer = fig.canvas.get_renderer()
                self.assertLess(
                    legend.get_window_extent(renderer).x1,
                    ax.get_window_extent(renderer).x1,
                )
                self.assertLess(
                    legend.get_window_extent(renderer).y0,
                    ax.get_window_extent(renderer).y0 + ax.bbox.height / 2,
                )
                self.assertEqual(len(ax.collections[0].get_offsets()), len(self.keys))
                self.assertEqual(ax.get_xlim(), (0, 1))


if __name__ == "__main__":
    unittest.main()
