import unittest

from qubo_library.interface.importer import import_mip
from qubo_library.solve.mip_solvers.gurobi_solver import GurobiSolver


class TestGurobiSolver(unittest.TestCase):

    def test_container_scheduling_run(self):

        model = import_mip(
            problem_path="tests/output",
            problem_filename="container_scheduling_test",
            mip_path="tests/output",
            mip_filename="container_scheduling_mip_test",
        )
        solver = GurobiSolver()
        solution = solver.solve(model)
        print(solution)
        print(solver.last_run_value)
        solver.dump_last_solution(path="tests/output")

    def test_independent_set_run(self):

        model = import_mip(
            problem_path="tests/output",
            problem_filename="independent_set_test",
            mip_path="tests/output",
            mip_filename="independent_set_mip_test",
        )
        solver = GurobiSolver()
        solution = solver.solve(model)
        print(solution)
        print(solver.last_run_value)
        solver.dump_last_solution(path="tests/output")

    def test_maximum_cut_run(self):

        model = import_mip(
            problem_path="tests/output",
            problem_filename="maximum_cut_test",
            mip_path="tests/output",
            mip_filename="maximum_cut_mip_test",
        )
        solver = GurobiSolver()
        solution = solver.solve(model)
        print(solution)
        print(solver.last_run_value)
        solver.dump_last_solution(path="tests/output")

    def test_portfolio_optimization_run(self):

        model = import_mip(
            problem_path="tests/output",
            problem_filename="portfolio_test",
            mip_path="tests/output",
            mip_filename="portfolio_mip_test",
        )
        solver = GurobiSolver()
        solution = solver.solve(model)
        print(solution)
        print(solver.last_run_value)
        solver.dump_last_solution(path="tests/output")

    def test_vehicle_routing_run(self):

        model = import_mip(
            problem_path="tests/output",
            problem_filename="vehicle_routing_test",
            mip_path="tests/output",
            mip_filename="vehicle_routing_mip_test",
        )
        solver = GurobiSolver()
        solution = solver.solve(model)
        print(solution)
        print(solver.last_run_value)
        solver.dump_last_solution(path="tests/output")


if __name__ == "__main__":
    unittest.main()
