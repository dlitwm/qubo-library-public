import unittest
from unittest.mock import MagicMock, mock_open, patch

from qubo_library.enums.problemnames import ProblemName
from qubo_library.solve.cqm_solvers.leap_hybrid_cqm_solver import LeapHybridCQMSolver


class TestLeapHybridCQMSolver(unittest.TestCase):

    @patch(
        "qubo_library.solve.cqm_solvers.leap_hybrid_cqm_solver.open",
        new_callable=mock_open,
        read_data="dummy-token",
    )
    @patch("qubo_library.solve.cqm_solvers.leap_hybrid_cqm_solver.LeapHybridCQMSampler")
    def test_solve_uses_default_time_limit_and_stores_feasible_solution(
        self, sampler_cls, _open_mock
    ):
        sampler = sampler_cls.return_value
        response = MagicMock()
        response.info = {"timing": {"run_time": 12}}
        response.data_vectors = {"is_feasible": [True, False]}
        response.variables = ["x_0", "x_1"]
        response._record = [
            ([0, 1], -1.0, None, None, False),
            ([1, 0], -3.0, None, None, True),
        ]
        sampler.sample_cqm.return_value = response

        model = MagicMock()
        model.problem_instance_id = "problem-1"
        model.model_instance_id = "model-1"
        model.problem_name = ProblemName.MAXIMUMCUTPROBLEM
        model.num_cqm_variables = 7
        model.cqm = object()
        model.evaluate.return_value = -3.0
        model.get_problem_value.return_value = 3.0

        solver = LeapHybridCQMSolver()
        solution = solver.solve(model)

        sampler.sample_cqm.assert_called_once_with(model.cqm, time_limit=14)
        model.evaluate.assert_called_once_with({"x_0": 1, "x_1": 0})
        model.get_problem_value.assert_called_once_with({"x_0": 1, "x_1": 0})

        self.assertEqual(solution, {"x_0": 1, "x_1": 0})
        self.assertEqual(solver.last_run_solution, {"x_0": 1, "x_1": 0})
        self.assertEqual(solver.last_run_problem_instance_id, "problem-1")
        self.assertEqual(solver.last_run_model_instance_id, "model-1")
        self.assertEqual(solver.last_run_problem_name, ProblemName.MAXIMUMCUTPROBLEM)
        self.assertEqual(solver.last_run_solver_settings, {"time_limit": 14})
        self.assertEqual(
            solver.last_run_information, {"timing": {"timing": {"run_time": 12}}}
        )
        self.assertEqual(solver.last_run_value, -3.0)

    @patch(
        "qubo_library.solve.cqm_solvers.leap_hybrid_cqm_solver.open",
        new_callable=mock_open,
        read_data="dummy-token",
    )
    @patch("qubo_library.solve.cqm_solvers.leap_hybrid_cqm_solver.LeapHybridCQMSampler")
    def test_solve_returns_none_when_all_samples_are_infeasible(
        self, sampler_cls, _open_mock
    ):
        sampler = sampler_cls.return_value
        response = MagicMock()
        response.info = {"timing": {"run_time": 5}}
        response.data_vectors = {"is_feasible": [False, False]}
        response.variables = ["x_0", "x_1"]
        response._record = [
            ([0, 1], -1.0, None, None, False),
            ([1, 0], -3.0, None, None, False),
        ]
        sampler.sample_cqm.return_value = response

        model = MagicMock()
        model.problem_instance_id = "problem-2"
        model.model_instance_id = "model-2"
        model.problem_name = ProblemName.MAXIMUMCUTPROBLEM
        model.num_cqm_variables = 4
        model.cqm = object()
        model.evaluate.return_value = None
        model.get_problem_value.return_value = None

        solver = LeapHybridCQMSolver(time_limit=9)
        solution = solver.solve(model)

        sampler.sample_cqm.assert_called_once_with(model.cqm, time_limit=9)
        model.evaluate.assert_called_once_with(None)
        model.get_problem_value.assert_called_once_with(None)

        self.assertIsNone(solution)
        self.assertIsNone(solver.last_run_solution)
        self.assertEqual(solver.last_run_solver_settings, {"time_limit": 9})
        self.assertIsNone(solver.last_run_value)


if __name__ == "__main__":
    unittest.main()
