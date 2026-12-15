import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qubo_library.build.mip_builder import build_mip_model
from qubo_library.enums.modelnames import MIPModelName
from qubo_library.enums.parameters import (
    ContainerSchedulingParameter,
    MaximumCutParameter,
    MaximumIndependentSetParameter,
    PortfolioOptimizationParameter,
    VehicleRoutingParameter,
)
from qubo_library.enums.problemnames import ProblemName
from qubo_library.interface.exporter import export_mip_model, export_problem


class TestMIPExport(unittest.TestCase):

    def test_vehicle_routing_mip_export_variable_count(self):
        for n in (2, 5):
            with self.subTest(n=n), tempfile.TemporaryDirectory() as output_dir:
                model_parameters = {
                    VehicleRoutingParameter.DISTANCEMATRIX.value: np.ones((n, n)),
                    VehicleRoutingParameter.NUMVEHICLES.value: 1,
                    VehicleRoutingParameter.VEHICLECAPACITY.value: n - 1,
                }
                model = build_mip_model(
                    problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
                    mip_model_name=MIPModelName.VEHICLEROUTINGMIP,
                    model_parameters=model_parameters,
                )
                expected = len(model.mip.x) + len(model.mip.u)
                self.assertEqual(expected, n * (n - 1) + n - 1)
                self.assertEqual(model.num_mip_variables, expected)

                export_mip_model(model, "problem", output_dir, filename="model")
                with (Path(output_dir) / "model.json").open() as exported_file:
                    self.assertEqual(
                        json.load(exported_file)["Num_Variables"], expected
                    )

    def test_container_scheduling_mip_export(self):
        num_bays = 2
        T = 20
        container_data = [
            [0, 10, 3, [1 for _ in range(num_bays)], []],
            [0, 10, 3, [1 for _ in range(num_bays)], []],
            [10, 19, 3, [1 for _ in range(num_bays)], []],
            [10, 19, 3, [1 for _ in range(num_bays)], []],
        ]
        bay_groups = []
        model_parameters = {
            ContainerSchedulingParameter.NUMBAYS.value: num_bays,
            ContainerSchedulingParameter.T.value: T,
            ContainerSchedulingParameter.CONTAINERDATA.value: container_data,
            ContainerSchedulingParameter.BAYGROUPS.value: bay_groups,
        }

        model = build_mip_model(
            problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
            mip_model_name=MIPModelName.CONTAINERSCHEDULINGMIP,
            model_parameters=model_parameters,
        )
        identifier = export_problem(
            problem=model, filename="container_scheduling_test", path="tests/output"
        )
        export_mip_model(
            mip_model=model,
            filename="container_scheduling_mip_test",
            unique_problem_identifier=identifier,
            path="tests/output",
        )

    def test_independent_set_mip_export(self):

        adjacency_matrix = np.random.random(size=(5, 5))
        model_parameters = {
            MaximumIndependentSetParameter.ADJACENCYMATRIX.value: adjacency_matrix
        }
        model = build_mip_model(
            problem_name=ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
            mip_model_name=MIPModelName.MAXIMUMINDEPENDENTSETMIP,
            model_parameters=model_parameters,
        )
        identifier = export_problem(
            problem=model, filename="independent_set_test", path="tests/output"
        )
        export_mip_model(
            mip_model=model,
            filename="independent_set_mip_test",
            unique_problem_identifier=identifier,
            path="tests/output",
        )

    def test_maximum_cut_mip_export(self):

        weighted_adjacency_matrix = 100 * np.random.random(size=(5, 5))
        model_parameters = {
            MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: weighted_adjacency_matrix
        }
        model = build_mip_model(
            problem_name=ProblemName.MAXIMUMCUTPROBLEM,
            mip_model_name=MIPModelName.MAXIMUMCUTMIP,
            model_parameters=model_parameters,
        )
        identifier = export_problem(
            problem=model, filename="maximum_cut_test", path="tests/output"
        )
        export_mip_model(
            mip_model=model,
            filename="maximum_cut_mip_test",
            unique_problem_identifier=identifier,
            path="tests/output",
        )

    def test_portfolio_optimization_mip_export(self):

        weights_values = {
            0: {0: [10, 5], 1: [20, 10]},
            1: {0: [5, 2], 1: [10, 3]},
            2: {0: [150, 50], 1: [400, 100]},
        }
        budget = 415
        verbund = [[0, 1]]
        leistungsabschlag = {(0, 1): 0}
        model_parameters = {
            PortfolioOptimizationParameter.WEIGHTSVALUES.value: weights_values,
            PortfolioOptimizationParameter.BUDGET.value: budget,
            PortfolioOptimizationParameter.VERBUND.value: verbund,
            PortfolioOptimizationParameter.LEISTUNGSABSCHLAG.value: leistungsabschlag,
        }
        model = build_mip_model(
            problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
            mip_model_name=MIPModelName.PORTFOLIOOPTIMIZATIONMIP,
            model_parameters=model_parameters,
        )
        identifier = export_problem(
            problem=model, filename="portfolio_test", path="tests/output"
        )
        export_mip_model(
            mip_model=model,
            filename="portfolio_mip_test",
            unique_problem_identifier=identifier,
            path="tests/output",
        )

    def test_vehicle_routing_mip_export(self):

        distance_matrix = 100 * np.random.random(size=(5, 5))
        model_parameters = {
            VehicleRoutingParameter.DISTANCEMATRIX.value: distance_matrix,
            VehicleRoutingParameter.NUMVEHICLES.value: 2,
            VehicleRoutingParameter.VEHICLECAPACITY.value: 4,
        }
        model = build_mip_model(
            problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
            mip_model_name=MIPModelName.VEHICLEROUTINGMIP,
            model_parameters=model_parameters,
        )
        identifier = export_problem(
            problem=model, filename="vehicle_routing_test", path="tests/output"
        )
        export_mip_model(
            mip_model=model,
            filename="vehicle_routing_mip_test",
            unique_problem_identifier=identifier,
            path="tests/output",
        )


if __name__ == "__main__":
    unittest.main()
