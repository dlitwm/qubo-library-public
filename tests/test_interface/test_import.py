import unittest

from qubo_library.interface.importer import import_model


class TestImport(unittest.TestCase):

    def test_container_scheduling_mip_import(self):
        _ = import_model(
            problem_path="tests/output",
            problem_filename="container_scheduling_test",
            model_path="tests/output",
            model_filename="container_scheduling_mip_test",
        )

    def test_independent_set_mip_import(self):

        _ = import_model(
            problem_path="tests/output",
            problem_filename="independent_set_test",
            model_path="tests/output",
            model_filename="independent_set_mip_test",
        )

    def test_maximum_cut_mip_import(self):

        _ = import_model(
            problem_path="tests/output",
            problem_filename="maximum_cut_test",
            model_path="tests/output",
            model_filename="maximum_cut_mip_test",
        )

    def test_portfolio_optimization_mip_import(self):

        _ = import_model(
            problem_path="tests/output",
            problem_filename="portfolio_test",
            model_path="tests/output",
            model_filename="portfolio_mip_test",
        )

    def test_vehicle_routing_mip_import(self):

        _ = import_model(
            problem_path="tests/output",
            problem_filename="vehicle_routing_test",
            model_path="tests/output",
            model_filename="vehicle_routing_mip_test",
        )

    def test_container_scheduling_qubo_import(self):

        _ = import_model(
            problem_path="tests/output",
            problem_filename="container_scheduling_test",
            model_path="tests/output",
            model_filename="container_scheduling_qubo_test",
        )

    def test_independent_set_qubo_import(self):

        _ = import_model(
            problem_path="tests/output",
            problem_filename="independent_set_test",
            model_path="tests/output",
            model_filename="independent_set_qubo_test",
        )

    def test_maximum_cut_qubo_import(self):

        _ = import_model(
            problem_path="tests/output",
            problem_filename="maximum_cut_test",
            model_path="tests/output",
            model_filename="maximum_cut_qubo_test",
        )

    def test_portfolio_optimization_qubo_import(self):

        _ = import_model(
            problem_path="tests/output",
            problem_filename="portfolio_test",
            model_path="tests/output",
            model_filename="portfolio_qubo_test",
        )

    def test_vehicle_routing_qubo_import(self):

        _ = import_model(
            problem_path="tests/output",
            problem_filename="vehicle_routing_test",
            model_path="tests/output",
            model_filename="vehicle_routing_qubo_test",
        )

    def test_container_scheduling_cqm_import(self):

        _ = import_model(
            problem_path="tests/output",
            problem_filename="container_scheduling_test",
            model_path="tests/output",
            model_filename="container_scheduling_cqm_test",
        )

    def test_independent_set_cqm_import(self):

        _ = import_model(
            problem_path="tests/output",
            problem_filename="independent_set_test",
            model_path="tests/output",
            model_filename="independent_set_cqm_test",
        )

    def test_vehicle_routing_cqm_import(self):
        _ = import_model(
            problem_path="tests/output",
            problem_filename="vehicle_routing_test",
            model_path="tests/output",
            model_filename="vehicle_routing_cqm_test",
        )

    def test_vehicle_routing_binary_cqm_import(self):
        _ = import_model(
            problem_path="tests/output",
            problem_filename="vehicle_routing_test",
            model_path="tests/output",
            model_filename="vehicle_routing_binary_cqm_test",
        )


if __name__ == "__main__":
    unittest.main()
