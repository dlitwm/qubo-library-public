import unittest

import numpy as np

from qubo_library.build.cqm_builder import build_cqm_model
from qubo_library.enums.modelnames import CQMModelName
from qubo_library.enums.parameters import MaximumCutParameter
from qubo_library.enums.problemnames import ProblemName
from qubo_library.interface.exporter import export_cqm_model, export_problem
from qubo_library.interface.importer import import_cqm


class TestCQMImport(unittest.TestCase):

    def test_container_scheduling_cqm_import(self):

        _ = import_cqm(problem_path="tests/output", problem_filename="container_scheduling_test",
                       cqm_path="tests/output", cqm_filename="container_scheduling_cqm_test")

    def test_independent_set_mip_import(self):

        _ = import_cqm(problem_path="tests/output", problem_filename="independent_set_test", 
                        cqm_path="tests/output", cqm_filename="independent_set_cqm_test")

    def test_vehicle_routing_cqm_import(self):

        _ = import_cqm(problem_path="tests/output", problem_filename="vehicle_routing_test", 
                        cqm_path="tests/output", cqm_filename="vehicle_routing_cqm_test")

    def test_portfolio_optimization_cqm_import(self):

        _ = import_cqm(problem_path="tests/output", problem_filename="portfolio_cqm_problem_test",
                        cqm_path="tests/output", cqm_filename="portfolio_cqm_test")

    def test_maximum_cut_cqm_roundtrip_import(self):

        weighted_adjacency_matrix = np.array([[0, 4, 2],
                                              [1, 0, 5],
                                              [3, 6, 0]])
        model_parameters = {MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: weighted_adjacency_matrix}
        model = build_cqm_model(problem_name=ProblemName.MAXIMUMCUTPROBLEM,
                                cqm_model_name=CQMModelName.MAXIMUMCUTCQM,
                                model_parameters=model_parameters)

        identifier = export_problem(problem=model,
                                    filename="maximum_cut_cqm_problem_roundtrip_test",
                                    path="tests/output")
        export_cqm_model(cqm_model=model,
                         filename="maximum_cut_cqm_roundtrip_test",
                         unique_problem_identifier=identifier,
                         path="tests/output")

        imported_model = import_cqm(problem_path="tests/output",
                                    problem_filename="maximum_cut_cqm_problem_roundtrip_test",
                                    cqm_path="tests/output",
                                    cqm_filename="maximum_cut_cqm_roundtrip_test")
        solution = {"x_0": 1, "x_1": 0, "x_2": 1,
                    "y_0_1": 1, "y_0_2": 0, "y_1_2": 1}

        self.assertEqual(imported_model.cqm_model_name, CQMModelName.MAXIMUMCUTCQM)
        self.assertEqual(imported_model.num_cqm_variables, model.num_cqm_variables)
        self.assertEqual(imported_model.get_problem_value(solution), model.get_problem_value(solution))

if __name__ == '__main__':
    unittest.main()