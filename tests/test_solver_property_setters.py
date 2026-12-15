import unittest

from qubo_library.solve.mip_solvers.gurobi_solver import GurobiSolver
from qubo_library.solve.qubo_solvers.dwave_quantum_solver import DWaveQuantumSolver
from qubo_library.solve.qubo_solvers.simulated_annealing_solver import (
    SimulatedAnnealingSolver,
)


class TestSolverPropertySetters(unittest.TestCase):

    def test_simulated_annealing_solver_defaults(self):
        solver = SimulatedAnnealingSolver()

        self.assertEqual(solver.num_reads, 100)
        self.assertEqual(solver.num_sweeps, 500)

    def test_dwave_quantum_solver_num_reads_property_assignment(self):
        solver = object.__new__(DWaveQuantumSolver)
        solver._num_reads = None

        solver.num_reads = 128

        self.assertEqual(solver.num_reads, 128)

    def test_simulated_annealing_solver_property_assignments(self):
        solver = object.__new__(SimulatedAnnealingSolver)
        solver._num_reads = None
        solver._num_sweeps = None

        solver.num_reads = 64
        solver.num_sweeps = 512

        self.assertEqual(solver.num_reads, 64)
        self.assertEqual(solver.num_sweeps, 512)

    def test_gurobi_solver_time_limit_wrapper_uses_property(self):
        solver = object.__new__(GurobiSolver)
        solver._time_limit = 0

        solver.time_limit = 30
        self.assertEqual(solver.time_limit, 30)

        solver.set_time_limit(45)
        self.assertEqual(solver.time_limit, 45)

    def test_gurobi_solver_default_time_limit_is_unbounded(self):
        solver = GurobiSolver()

        self.assertEqual(solver.time_limit, 0)


if __name__ == "__main__":
    unittest.main()
