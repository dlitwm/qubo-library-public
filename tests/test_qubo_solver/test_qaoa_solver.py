import unittest
import warnings

warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    module=r"qiskit_aer\..*",
)
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    module=r"qiskit\..*",
)

import numpy as np
from qiskit_aer import AerSimulator

from qubo_library.model.qubo_models.general_qubo_qubo import GeneralQUBOQUBOModel
from qubo_library.solve.qubo_solvers.qaoa_solver import QAOASolver


class TestQAOASolver(unittest.TestCase):

    def _solve_small_general_qubo(self, qubo_matrix: np.ndarray):
        model = GeneralQUBOQUBOModel(qubo_matrix=qubo_matrix)
        backend = AerSimulator(method="statevector")
        solver = QAOASolver(
            backend=backend, title="QAOA_LOCAL", num_reps=1, num_shots=16
        )

        solution = solver.solve(model)
        value, penalties = model.evaluate(solution)

        self.assertEqual(len(solution), model.num_qubo_variables)
        self.assertTrue(all(bit in (0, 1) for bit in solution.values()))
        self.assertEqual(sum(penalties), 0)

        return solver, model, solution, value

    def test_two_variable_general_qubo_run(self):
        qubo_matrix = np.array(
            [
                [1.0, -2.0],
                [0.0, 1.0],
            ]
        )

        _, _, solution, value = self._solve_small_general_qubo(qubo_matrix)

        self.assertIsNotNone(solution)
        self.assertLessEqual(value, 0.0)

    def test_three_variable_general_qubo_run(self):
        qubo_matrix = np.array(
            [
                [1.0, -1.0, 0.0],
                [0.0, 1.0, -1.0],
                [0.0, 0.0, 1.0],
            ]
        )

        _, _, solution, value = self._solve_small_general_qubo(qubo_matrix)

        self.assertIsNotNone(solution)
        self.assertLessEqual(value, 1.0)


if __name__ == "__main__":
    unittest.main()
