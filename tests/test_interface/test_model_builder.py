import tempfile
import unittest

import numpy as np
import pyomo.environ as pyo

from qubo_library.build.model_builder import build_model
from qubo_library.build.qubo_builder import build_qubo_model
from qubo_library.enums.modelnames import (
    CQMModelName,
    MIPModelName,
    ModelName,
    QUBOModelName,
)
from qubo_library.enums.parameters import (
    ContainerSchedulingParameter,
    GeneralQUBOParameter,
    MaximumCutParameter,
    MaximumIndependentSetParameter,
    PortfolioOptimizationParameter,
    VehicleRoutingParameter,
)
from qubo_library.enums.problemnames import ProblemName
from qubo_library.interface.exporter import export_model, export_problem
from qubo_library.interface.importer import import_model


class TestModelBuilder(unittest.TestCase):

    def test_container_scheduling_bay_groups(self):
        model_names = (
            MIPModelName.CONTAINERSCHEDULINGMIP,
            QUBOModelName.CONTAINERSCHEDULINGQUBO,
            CQMModelName.CONTAINERSCHEDULINGCQM,
        )
        assignments = {
            "same_group": {"x_0_0_0": 1, "x_1_1_0": 1},
            "different_groups": {"x_0_0_0": 1, "x_2_1_0": 1},
        }
        for selected in assignments.values():
            for bay in range(3):
                for container in range(2):
                    selected.setdefault(f"x_{bay}_{container}_0", 0)

        for bay_groups, same_group_feasible in (([[0, 1], [2]], True), ([], False)):
            expected_groups = bay_groups or [[0], [1], [2]]
            parameters = {
                ContainerSchedulingParameter.NUMBAYS.value: 3,
                ContainerSchedulingParameter.T.value: 1,
                ContainerSchedulingParameter.CONTAINERDATA.value: [
                    [0, 0, 1, [1, 1, 1], [1]],
                    [0, 0, 1, [1, 1, 1], [0]],
                ],
                ContainerSchedulingParameter.BAYGROUPS.value: bay_groups,
            }
            for model_name in model_names:
                with self.subTest(
                    model=model_name, bay_groups=bay_groups
                ), tempfile.TemporaryDirectory() as output_dir:
                    model = build_model(
                        ProblemName.CONTAINERSCHEDULINGPROBLEM, model_name, parameters
                    )
                    problem_id = export_problem(model, output_dir, filename="problem")
                    export_model(model, problem_id, output_dir, filename="model")
                    restored = import_model(output_dir, "problem", output_dir, "model")

                    for instance in (model, restored):
                        self.assertEqual(
                            instance.problem_parameters[
                                ContainerSchedulingParameter.BAYGROUPS.value
                            ],
                            expected_groups,
                        )
                        for label, assignment in assignments.items():
                            if model_name == MIPModelName.CONTAINERSCHEDULINGMIP:
                                for (
                                    bay,
                                    container,
                                    time,
                                ), variable in instance.mip.x.items():
                                    variable.set_value(
                                        assignment[f"x_{bay}_{container}_{time}"]
                                    )
                                feasible = all(
                                    (
                                        constraint.lower is None
                                        or pyo.value(constraint.body)
                                        >= pyo.value(constraint.lower)
                                    )
                                    and (
                                        constraint.upper is None
                                        or pyo.value(constraint.body)
                                        <= pyo.value(constraint.upper)
                                    )
                                    for constraint in instance.mip.component_data_objects(
                                        pyo.Constraint, active=True
                                    )
                                )
                            elif model_name == QUBOModelName.CONTAINERSCHEDULINGQUBO:
                                feasible = all(
                                    penalty == 0
                                    for penalty in instance.evaluate(assignment)[1]
                                )
                            else:
                                feasible = instance.cqm.check_feasible(assignment)
                            self.assertEqual(
                                feasible, label == "same_group" and same_group_feasible
                            )

    def test_container_scheduling_mip_build(self):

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
        build_model(
            problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
            model_name=MIPModelName.CONTAINERSCHEDULINGMIP,
            model_parameters=model_parameters,
        )

    def test_independent_set_mip_build(self):

        adjacency_matrix = np.random.random(size=(5, 5))
        model_parameters = {
            MaximumIndependentSetParameter.ADJACENCYMATRIX.value: adjacency_matrix,
            MaximumIndependentSetParameter.NODEWEIGHTS.value: [1 for _ in range(5)],
        }
        build_model(
            problem_name=ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
            model_name=MIPModelName.MAXIMUMINDEPENDENTSETMIP,
            model_parameters=model_parameters,
        )

    def test_maximum_cut_mip_build(self):

        weighted_adjacency_matrix = 100 * np.random.random(size=(5, 5))
        model_parameters = {
            MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: weighted_adjacency_matrix
        }
        build_model(
            problem_name=ProblemName.MAXIMUMCUTPROBLEM,
            model_name=MIPModelName.MAXIMUMCUTMIP,
            model_parameters=model_parameters,
        )

    def test_portfolio_optimization_mip_build(self):

        weights_values = {
            0: {0: [10, 5], 1: [20, 10]},
            1: {0: [5, 2], 1: [10, 3]},
            2: {0: [150, 50], 1: [400, 100]},
        }
        budget = 10000
        verbund = [[0, 1]]
        leistungsabschlag = {(0, 1): 0.2}
        model_parameters = {
            PortfolioOptimizationParameter.WEIGHTSVALUES.value: weights_values,
            PortfolioOptimizationParameter.BUDGET.value: budget,
            PortfolioOptimizationParameter.VERBUND.value: verbund,
            PortfolioOptimizationParameter.LEISTUNGSABSCHLAG.value: leistungsabschlag,
        }
        build_model(
            problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
            model_name=MIPModelName.PORTFOLIOOPTIMIZATIONMIP,
            model_parameters=model_parameters,
        )

    def test_vehicle_routing_mip_build(self):

        distance_matrix = 100 * np.random.random(size=(5, 5))
        model_parameters = {
            VehicleRoutingParameter.DISTANCEMATRIX.value: distance_matrix,
            VehicleRoutingParameter.NUMVEHICLES.value: 2,
            VehicleRoutingParameter.VEHICLECAPACITY.value: 3,
        }
        build_model(
            problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
            model_name=MIPModelName.VEHICLEROUTINGMIP,
            model_parameters=model_parameters,
        )

    def test_container_scheduling_qubo_build(self):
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
        # penalty_factors = [1000, 1000, 1000]
        penalty_factors = None
        model = build_model(
            problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
            model_name=QUBOModelName.CONTAINERSCHEDULINGQUBO,
            model_parameters=model_parameters,
            penalty_factors=penalty_factors,
        )
        self.assertIn((0, 2, 18), model.constant_zeros)
        self.assertNotIn((0, 2, 17), model.constant_zeros)

    def test_container_scheduling_cqm_build(self):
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
        build_model(
            problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
            model_name=CQMModelName.CONTAINERSCHEDULINGCQM,
            model_parameters=model_parameters,
        )

    def test_independent_set_qubo_build(self):
        # penalty_factors = [1000]
        penalty_factors = None
        adjacency_matrix = np.random.random(size=(5, 5))
        model_parameters = {
            MaximumIndependentSetParameter.ADJACENCYMATRIX.value: adjacency_matrix
        }
        build_qubo_model(
            problem_name=ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
            qubo_model_name=QUBOModelName.MAXIMUMINDEPENDENTSETQUBO,
            model_parameters=model_parameters,
            penalty_factors=penalty_factors,
        )

    def test_maximum_cut_qubo_build(self):
        penalty_factors = None
        weighted_adjacency_matrix = 100 * np.random.random(size=(5, 5))
        model_parameters = {
            MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: weighted_adjacency_matrix
        }
        build_qubo_model(
            problem_name=ProblemName.MAXIMUMCUTPROBLEM,
            qubo_model_name=QUBOModelName.MAXIMUMCUTQUBO,
            model_parameters=model_parameters,
            penalty_factors=penalty_factors,
        )

    def test_portfolio_optimization_qubo_build(self):
        # penalty_factors = [1000, 1000, 1000]
        penalty_factors = None
        weights_values = {
            0: {0: [10, 5], 1: [20, 10]},
            1: {0: [5, 2], 1: [10, 3]},
            2: {0: [150, 50], 1: [400, 100]},
        }
        budget = 10000
        verbund = [[0, 1]]
        leistungsabschlag = {(0, 1): 1}
        model_parameters = {
            PortfolioOptimizationParameter.WEIGHTSVALUES.value: weights_values,
            PortfolioOptimizationParameter.BUDGET.value: budget,
            PortfolioOptimizationParameter.VERBUND.value: verbund,
            PortfolioOptimizationParameter.LEISTUNGSABSCHLAG.value: leistungsabschlag,
        }
        model = build_qubo_model(
            problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
            qubo_model_name=QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO,
            model_parameters=model_parameters,
            penalty_factors=penalty_factors,
        )
        self.assertEqual(model._penalty_factors, [171, 171, 341])

    def test_portfolio_optimization_cqm_build(self):

        weights_values = {
            0: {0: [10, 5], 1: [20, 11]},
            1: {0: [8, 4], 1: [15, 9]},
            2: {0: [7, 3]},
        }
        budget = 100
        verbund = [[0, 1]]
        leistungsabschlag = {(0, 1): 0.2}
        model_parameters = {
            PortfolioOptimizationParameter.WEIGHTSVALUES.value: weights_values,
            PortfolioOptimizationParameter.BUDGET.value: budget,
            PortfolioOptimizationParameter.VERBUND.value: verbund,
            PortfolioOptimizationParameter.LEISTUNGSABSCHLAG.value: leistungsabschlag,
        }
        build_model(
            problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
            model_name=CQMModelName.PORTFOLIOOPTIMIZATIONCQM,
            model_parameters=model_parameters,
        )

    def test_vehicle_routing_qubo_build(self):
        # penalty_factors = [1000, 1000, 1000, 1000]
        penalty_factors = None
        distance_matrix = 100 * np.random.random(size=(5, 5))
        model_parameters = {
            VehicleRoutingParameter.DISTANCEMATRIX.value: distance_matrix,
            VehicleRoutingParameter.NUMVEHICLES.value: 2,
            VehicleRoutingParameter.VEHICLECAPACITY.value: 3,
        }
        build_qubo_model(
            problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
            qubo_model_name=QUBOModelName.VEHICLEROUTINGQUBO,
            model_parameters=model_parameters,
            penalty_factors=penalty_factors,
        )

    def test_general_qubo_build(self):
        # penalty_factors = []
        penalty_factors = None
        with open("tests/input/tmp0.coo") as f:
            coo = f.read()

        model_parameters = {GeneralQUBOParameter.QUBOMATRIX.value: coo}
        build_qubo_model(
            problem_name=ProblemName.GENERALQUBOPROBLEM,
            qubo_model_name=QUBOModelName.GENERALQUBO,
            model_parameters=model_parameters,
            penalty_factors=penalty_factors,
        )

    def test_container_scheduling_horizon_boundary(self):
        parameters = {
            ContainerSchedulingParameter.NUMBAYS.value: 1,
            ContainerSchedulingParameter.T.value: 3,
            ContainerSchedulingParameter.CONTAINERDATA.value: [[0, 2, 2, [1], []]],
            ContainerSchedulingParameter.BAYGROUPS.value: [],
        }
        for model_name in (
            MIPModelName.CONTAINERSCHEDULINGMIP,
            QUBOModelName.CONTAINERSCHEDULINGQUBO,
            CQMModelName.CONTAINERSCHEDULINGCQM,
        ):
            with self.subTest(model=model_name):
                model = build_model(
                    ProblemName.CONTAINERSCHEDULINGPROBLEM, model_name, parameters
                )
                if model_name == MIPModelName.CONTAINERSCHEDULINGMIP:
                    self.assertFalse(model.mip.x[0, 0, 1].fixed)
                    self.assertTrue(model.mip.x[0, 0, 2].fixed)
                else:
                    variables = (
                        model.bqm.variables
                        if model_name == QUBOModelName.CONTAINERSCHEDULINGQUBO
                        else model.cqm.variables
                    )
                    self.assertIn("x_0_0_1", variables)
                    self.assertNotIn("x_0_0_2", variables)


if __name__ == "__main__":
    unittest.main()
