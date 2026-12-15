import unittest

from qubo_library.interface.importer import import_qubo


class TestQuboImport(unittest.TestCase):

    def test_container_scheduling_qubo_import(self):

        _ = import_qubo(
            problem_path="tests/output",
            problem_filename="container_scheduling_test",
            qubo_path="tests/output",
            qubo_filename="container_scheduling_qubo_test",
        )

    def test_independent_set_qubo_import(self):

        _ = import_qubo(
            problem_path="tests/output",
            problem_filename="independent_set_test",
            qubo_path="tests/output",
            qubo_filename="independent_set_qubo_test",
        )

    def test_maximum_cut_qubo_import(self):

        _ = import_qubo(
            problem_path="tests/output",
            problem_filename="maximum_cut_test",
            qubo_path="tests/output",
            qubo_filename="maximum_cut_qubo_test",
        )

    def test_portfolio_optimization_qubo_import(self):

        _ = import_qubo(
            problem_path="tests/output",
            problem_filename="portfolio_test",
            qubo_path="tests/output",
            qubo_filename="portfolio_qubo_test",
        )

    def test_vehicle_routing_qubo_import(self):

        _ = import_qubo(
            problem_path="tests/output",
            problem_filename="vehicle_routing_test",
            qubo_path="tests/output",
            qubo_filename="vehicle_routing_qubo_test",
        )


if __name__ == "__main__":
    unittest.main()
