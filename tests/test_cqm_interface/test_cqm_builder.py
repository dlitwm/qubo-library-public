import unittest

import numpy as np

from qubo_library.build.cqm_builder import build_cqm_model
from qubo_library.build.qubo_builder import build_qubo_model
from qubo_library.enums.modelnames import CQMModelName, QUBOModelName
from qubo_library.enums.parameters import (
    ContainerSchedulingParameter,
    MaximumCutParameter,
    MaximumIndependentSetParameter,
    PortfolioOptimizationParameter,
    VehicleRoutingParameter,
)
from qubo_library.enums.problemnames import ProblemName


class TestCQMBuilder(unittest.TestCase):

    def test_container_scheduling_cqm_build(self):

        num_bays = 2
        T = 8
        container_data = [
            [0, 3, 2, [1 for _ in range(num_bays)], [1]],
            [1, 5, 2, [1 for _ in range(num_bays)], [0]],
            [3, 7, 2, [1 for _ in range(num_bays)], []],
        ]
        bay_groups = [[0], [1]]
        model_parameters = {
            ContainerSchedulingParameter.NUMBAYS.value: num_bays,
            ContainerSchedulingParameter.T.value: T,
            ContainerSchedulingParameter.CONTAINERDATA.value: container_data,
            ContainerSchedulingParameter.BAYGROUPS.value: bay_groups,
        }
        model = build_cqm_model(
            problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
            cqm_model_name=CQMModelName.CONTAINERSCHEDULINGCQM,
            model_parameters=model_parameters,
        )
        self.assertNotIn((0, 2, 7), model._x)
        self.assertIn((0, 2, 6), model._x)

    def test_container_scheduling_group_without_admissible_bays(self):
        parameters = {
            ContainerSchedulingParameter.NUMBAYS.value: 3,
            ContainerSchedulingParameter.T.value: 2,
            ContainerSchedulingParameter.CONTAINERDATA.value: [
                [0, 1, 1, [1, 0, 0], [1]],
                [0, 1, 1, [1, 1, 0], [0]],
            ],
            ContainerSchedulingParameter.BAYGROUPS.value: [[0], [1], [2]],
        }
        model = build_cqm_model(
            problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
            cqm_model_name=CQMModelName.CONTAINERSCHEDULINGCQM,
            model_parameters=parameters,
        )
        same_group = {variable: 0 for variable in model.cqm.variables}
        same_group["x_0_0_0"] = 1
        same_group["x_0_1_1"] = 1
        different_groups = {variable: 0 for variable in model.cqm.variables}
        different_groups["x_0_0_0"] = 1
        different_groups["x_1_1_0"] = 1

        self.assertTrue(model.cqm.check_feasible(same_group))
        self.assertFalse(model.cqm.check_feasible(different_groups))

    def test_container_scheduling_container_without_admissible_starts(self):
        for other_container in ([], [[0, 0, 1, [1], []]]):
            with self.subTest(other_container=other_container):
                parameters = {
                    ContainerSchedulingParameter.NUMBAYS.value: 1,
                    ContainerSchedulingParameter.T.value: 1,
                    ContainerSchedulingParameter.CONTAINERDATA.value: [
                        [0, 0, 2, [1], []]
                    ]
                    + other_container,
                    ContainerSchedulingParameter.BAYGROUPS.value: [],
                }
                model = build_cqm_model(
                    problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
                    cqm_model_name=CQMModelName.CONTAINERSCHEDULINGCQM,
                    model_parameters=parameters,
                )
                self.assertFalse(
                    model.cqm.check_feasible(
                        {variable: 1 for variable in model.cqm.variables}
                    )
                )

    def test_independent_set_mip_build(self):

        adjacency_matrix = np.random.random(size=(5, 5))
        model_parameters = {
            MaximumIndependentSetParameter.ADJACENCYMATRIX.value: adjacency_matrix,
            MaximumIndependentSetParameter.NODEWEIGHTS.value: [1 for _ in range(5)],
        }
        build_cqm_model(
            problem_name=ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
            cqm_model_name=CQMModelName.MAXIMUMINDEPENDENTSETCQM,
            model_parameters=model_parameters,
        )

    def test_vehicle_routing_cqm_build(self):

        distance_matrix = np.random.random(size=(5, 5))
        num_vehicles = 2
        vehicle_capacity = 10
        model_parameters = {
            VehicleRoutingParameter.DISTANCEMATRIX.value: distance_matrix,
            VehicleRoutingParameter.NUMVEHICLES.value: num_vehicles,
            VehicleRoutingParameter.VEHICLECAPACITY.value: vehicle_capacity,
        }
        build_cqm_model(
            problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
            cqm_model_name=CQMModelName.VEHICLEROUTINGCQM,
            model_parameters=model_parameters,
        )

    def test_vehicle_routing_binary_cqm_problem_value_and_interpretation(self):

        distance_matrix = np.array([[0, 5, 7], [5, 0, 4], [7, 4, 0]])
        model_parameters = {
            VehicleRoutingParameter.DISTANCEMATRIX.value: distance_matrix,
            VehicleRoutingParameter.NUMVEHICLES.value: 1,
            VehicleRoutingParameter.VEHICLECAPACITY.value: 2,
        }
        cqm = build_cqm_model(
            problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
            cqm_model_name=CQMModelName.VEHICLEROUTINGBINARYCQM,
            model_parameters=model_parameters,
        )

        solution = {"x_1_0_0": 1, "x_1_0_1": 0, "x_2_0_0": 0, "x_2_0_1": 1}

        expected_route_length = (
            distance_matrix[0, 1] + distance_matrix[1, 2] + distance_matrix[2, 0]
        )
        status, _explanation, interpretation, _infeasibility_information = (
            cqm.interpret(solution)
        )

        self.assertEqual(status, "Solution is FEASIBLE")
        self.assertEqual(interpretation["vehicle_routes"]["Vehicle_0"], [0, 1, 2, 0])
        self.assertEqual(interpretation["sum_of_route_lengths"], expected_route_length)
        self.assertEqual(cqm.get_problem_value(solution), expected_route_length)

    def test_maximum_cut_cqm_build(self):

        weighted_adjacency_matrix = 100 * np.random.random(size=(5, 5))
        model_parameters = {
            MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: weighted_adjacency_matrix
        }
        build_cqm_model(
            problem_name=ProblemName.MAXIMUMCUTPROBLEM,
            cqm_model_name=CQMModelName.MAXIMUMCUTCQM,
            model_parameters=model_parameters,
        )

    def test_maximum_cut_cqm_problem_value_matches_qubo(self):

        weighted_adjacency_matrix = np.array([[0, 4, 2], [1, 0, 5], [3, 6, 0]])
        model_parameters = {
            MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: weighted_adjacency_matrix
        }

        cqm = build_cqm_model(
            problem_name=ProblemName.MAXIMUMCUTPROBLEM,
            cqm_model_name=CQMModelName.MAXIMUMCUTCQM,
            model_parameters=model_parameters,
        )
        qubo = build_qubo_model(
            problem_name=ProblemName.MAXIMUMCUTPROBLEM,
            qubo_model_name=QUBOModelName.MAXIMUMCUTQUBO,
            model_parameters=model_parameters,
        )

        qubo_solution = {"x_0": 1, "x_1": 0, "x_2": 1}
        cqm_solution = {
            "x_0": 1,
            "x_1": 0,
            "x_2": 1,
            "y_0_1": 1,
            "y_0_2": 0,
            "y_1_2": 1,
        }

        expected_cut_value = 0.5 * (
            weighted_adjacency_matrix[0, 1]
            + weighted_adjacency_matrix[1, 0]
            + weighted_adjacency_matrix[1, 2]
            + weighted_adjacency_matrix[2, 1]
        )

        self.assertEqual(cqm.get_problem_value(cqm_solution), expected_cut_value)
        self.assertEqual(qubo.get_problem_value(qubo_solution), expected_cut_value)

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
        build_cqm_model(
            problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
            cqm_model_name=CQMModelName.PORTFOLIOOPTIMIZATIONCQM,
            model_parameters=model_parameters,
        )

    def test_portfolio_optimization_cqm_problem_value_matches_qubo(self):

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

        cqm = build_cqm_model(
            problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
            cqm_model_name=CQMModelName.PORTFOLIOOPTIMIZATIONCQM,
            model_parameters=model_parameters,
        )
        qubo = build_qubo_model(
            problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
            qubo_model_name=QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO,
            model_parameters=model_parameters,
        )

        qubo_solution = {
            "x_0_0": 0,
            "x_0_1": 1,
            "x_1_0": 0,
            "x_1_1": 1,
            "x_2_0": 1,
            "y_0": 1,
            "y_1": 1,
            "y_2": 1,
            "slack_0": 0,
            "slack_1": 1,
            "slack_2": 0,
            "slack_3": 1,
            "slack_4": 1,
            "slack_5": 1,
            "slack_6": 0,
        }
        cqm_solution = {
            "x_0_0": 0,
            "x_0_1": 1,
            "x_1_0": 0,
            "x_1_1": 1,
            "x_2_0": 1,
            "y_0_1": 1,
        }

        expected_value = 11 + 9 + 3 - 0.2 * (11 + 9)

        self.assertAlmostEqual(
            cqm.get_problem_value(cqm_solution), expected_value, places=6
        )
        self.assertAlmostEqual(
            qubo.get_problem_value(qubo_solution), expected_value, places=6
        )


if __name__ == "__main__":
    unittest.main()
