import unittest
from qubo_library.build.cqm_builder import build_cqm_model
from qubo_library.build.qubo_builder import build_qubo_model

from qubo_library.enums.modelnames import CQMModelName
from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.enums.problemnames import ProblemName
from qubo_library.enums.parameters import ContainerSchedulingParameter, MaximumIndependentSetParameter, MaximumCutParameter, PortfolioOptimizationParameter, VehicleRoutingParameter

import numpy as np

class TestCQMBuilder(unittest.TestCase):

    def test_container_scheduling_cqm_build(self):

        num_bays = 2
        T = 8
        container_data = [[0, 3, 2, [1 for _ in range(num_bays)], [1]],
                          [1, 5, 2, [1 for _ in range(num_bays)], [0]],
                          [3, 7, 1, [1 for _ in range(num_bays)], []]]
        bay_groups = [[0], [1]]
        model_parameters = {ContainerSchedulingParameter.NUMBAYS.value: num_bays,
                            ContainerSchedulingParameter.T.value: T,
                            ContainerSchedulingParameter.CONTAINERDATA.value: container_data,
                            ContainerSchedulingParameter.BAYGROUPS.value: bay_groups}
        build_cqm_model(problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
                        cqm_model_name=CQMModelName.CONTAINERSCHEDULINGCQM,
                        model_parameters=model_parameters)
        
    def test_independent_set_mip_build(self):

        adjacency_matrix = np.random.random(size=(5,5))
        model_parameters = {MaximumIndependentSetParameter.ADJACENCYMATRIX.value: adjacency_matrix,
                            MaximumIndependentSetParameter.NODEWEIGHTS.value: [1 for _ in range(5)]}
        build_cqm_model(problem_name=ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
                        cqm_model_name=CQMModelName.MAXIMUMINDEPENDENTSETCQM, 
                        model_parameters=model_parameters)
        
    def test_vehicle_routing_cqm_build(self):

        distance_matrix = np.random.random(size=(5,5))
        num_vehicles = 2
        vehicle_capacity = 10
        model_parameters = {VehicleRoutingParameter.DISTANCEMATRIX.value: distance_matrix,
                            VehicleRoutingParameter.NUMVEHICLES.value: num_vehicles,
                            VehicleRoutingParameter.VEHICLECAPACITY.value: vehicle_capacity}
        build_cqm_model(problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
                        cqm_model_name=CQMModelName.VEHICLEROUTINGCQM, 
                        model_parameters=model_parameters)

    def test_vehicle_routing_binary_cqm_problem_value_and_interpretation(self):

        distance_matrix = np.array([[0, 5, 7],
                                    [5, 0, 4],
                                    [7, 4, 0]])
        model_parameters = {VehicleRoutingParameter.DISTANCEMATRIX.value: distance_matrix,
                            VehicleRoutingParameter.NUMVEHICLES.value: 1,
                            VehicleRoutingParameter.VEHICLECAPACITY.value: 2}
        cqm = build_cqm_model(problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
                              cqm_model_name=CQMModelName.VEHICLEROUTINGBINARYCQM,
                              model_parameters=model_parameters)

        solution = {"x_1_0_0": 1,
                    "x_1_0_1": 0,
                    "x_2_0_0": 0,
                    "x_2_0_1": 1}

        expected_route_length = distance_matrix[0, 1] + distance_matrix[1, 2] + distance_matrix[2, 0]
        status, _explanation, interpretation, _infeasibility_information = cqm.interpret(solution)

        self.assertEqual(status, "Solution is FEASIBLE")
        self.assertEqual(interpretation["vehicle_routes"]["Vehicle_0"], [0, 1, 2, 0])
        self.assertEqual(interpretation["sum_of_route_lengths"], expected_route_length)
        self.assertEqual(cqm.get_problem_value(solution), expected_route_length)

    def test_maximum_cut_cqm_build(self):

        weighted_adjacency_matrix = 100 * np.random.random(size=(5, 5))
        model_parameters = {MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: weighted_adjacency_matrix}
        build_cqm_model(problem_name=ProblemName.MAXIMUMCUTPROBLEM,
                        cqm_model_name=CQMModelName.MAXIMUMCUTCQM,
                        model_parameters=model_parameters)

    def test_maximum_cut_cqm_problem_value_matches_qubo(self):

        weighted_adjacency_matrix = np.array([[0, 4, 2],
                                              [1, 0, 5],
                                              [3, 6, 0]])
        model_parameters = {MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: weighted_adjacency_matrix}

        cqm = build_cqm_model(problem_name=ProblemName.MAXIMUMCUTPROBLEM,
                              cqm_model_name=CQMModelName.MAXIMUMCUTCQM,
                              model_parameters=model_parameters)
        qubo = build_qubo_model(problem_name=ProblemName.MAXIMUMCUTPROBLEM,
                                qubo_model_name=QUBOModelName.MAXIMUMCUTQUBO,
                                model_parameters=model_parameters)

        qubo_solution = {"x_0": 1, "x_1": 0, "x_2": 1}
        cqm_solution = {"x_0": 1, "x_1": 0, "x_2": 1,
                        "y_0_1": 1, "y_0_2": 0, "y_1_2": 1}

        expected_cut_value = 0.5 * (
            weighted_adjacency_matrix[0, 1] + weighted_adjacency_matrix[1, 0]
            + weighted_adjacency_matrix[1, 2] + weighted_adjacency_matrix[2, 1]
        )

        self.assertEqual(cqm.get_problem_value(cqm_solution), expected_cut_value)
        self.assertEqual(qubo.get_problem_value(qubo_solution), expected_cut_value)

    def test_portfolio_optimization_cqm_build(self):

        weights_values = {0: {0: [10, 5], 1: [20, 11]},
                          1: {0: [8, 4], 1: [15, 9]},
                          2: {0: [7, 3]}}
        budget = 100
        verbund = [[0, 1]]
        leistungsabschlag = {(0, 1): 0.2}
        model_parameters = {PortfolioOptimizationParameter.WEIGHTSVALUES.value: weights_values,
                            PortfolioOptimizationParameter.BUDGET.value: budget,
                            PortfolioOptimizationParameter.VERBUND.value: verbund,
                            PortfolioOptimizationParameter.LEISTUNGSABSCHLAG.value: leistungsabschlag}
        build_cqm_model(problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
                        cqm_model_name=CQMModelName.PORTFOLIOOPTIMIZATIONCQM,
                        model_parameters=model_parameters)

    def test_portfolio_optimization_cqm_problem_value_matches_qubo(self):

        weights_values = {0: {0: [10, 5], 1: [20, 11]},
                          1: {0: [8, 4], 1: [15, 9]},
                          2: {0: [7, 3]}}
        budget = 100
        verbund = [[0, 1]]
        leistungsabschlag = {(0, 1): 0.2}
        model_parameters = {PortfolioOptimizationParameter.WEIGHTSVALUES.value: weights_values,
                            PortfolioOptimizationParameter.BUDGET.value: budget,
                            PortfolioOptimizationParameter.VERBUND.value: verbund,
                            PortfolioOptimizationParameter.LEISTUNGSABSCHLAG.value: leistungsabschlag}

        cqm = build_cqm_model(problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
                              cqm_model_name=CQMModelName.PORTFOLIOOPTIMIZATIONCQM,
                              model_parameters=model_parameters)
        qubo = build_qubo_model(problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
                                qubo_model_name=QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO,
                                model_parameters=model_parameters)

        qubo_solution = {"x_0_0": 0, "x_0_1": 1,
                 "x_1_0": 0, "x_1_1": 1,
                 "x_2_0": 1,
                 "y_0": 1, "y_1": 1, "y_2": 1,
                 "slack_0": 0, "slack_1": 1, "slack_2": 0,
                 "slack_3": 1, "slack_4": 1, "slack_5": 1, "slack_6": 0}
        cqm_solution = {"x_0_0": 0, "x_0_1": 1,
                        "x_1_0": 0, "x_1_1": 1,
                        "x_2_0": 1,
                        "y_0_1": 1}

        expected_value = 11 + 9 + 3 - 0.2 * (11 + 9)

        self.assertAlmostEqual(cqm.get_problem_value(cqm_solution), expected_value, places=6)
        self.assertAlmostEqual(qubo.get_problem_value(qubo_solution), expected_value, places=6)
        
if __name__ == '__main__':
    unittest.main()