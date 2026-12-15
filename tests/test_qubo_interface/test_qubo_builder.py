import unittest

import dimod
import numpy as np

from qubo_library.build.qubo_builder import build_qubo_model
from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.enums.parameters import (
    ContainerSchedulingParameter,
    GeneralQUBOParameter,
    MaximumCutParameter,
    MaximumIndependentSetParameter,
    PortfolioOptimizationParameter,
    VehicleRoutingParameter,
)
from qubo_library.enums.problemnames import ProblemName
from qubo_library.model.qubo_models.maximum_independent_set_qubo import (
    MaximumIndependentSetQUBOModel,
)


class TestQuboBuilder(unittest.TestCase):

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
        build_qubo_model(
            problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
            qubo_model_name=QUBOModelName.CONTAINERSCHEDULINGQUBO,
            model_parameters=model_parameters,
            penalty_factors=penalty_factors,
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
        build_qubo_model(
            problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
            qubo_model_name=QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO,
            model_parameters=model_parameters,
            penalty_factors=penalty_factors,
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

    def test_independent_set_default_weights_and_edgeless_graph(self):
        cases = (
            (np.array([[0, 1], [1, 0]]), None, -1),
            (np.zeros((2, 2), dtype=int), np.array([2, 3]), -5),
        )
        for adjacency, weights, optimum in cases:
            with self.subTest(adjacency=adjacency.tolist()):
                model = MaximumIndependentSetQUBOModel(adjacency, node_weights=weights)
                self.assertEqual(
                    dimod.ExactSolver().sample(model.bqm).first.energy, optimum
                )

    def test_container_scheduling_qubo_without_admissible_starts(self):
        parameters = {
            ContainerSchedulingParameter.NUMBAYS.value: 1,
            ContainerSchedulingParameter.T.value: 1,
            ContainerSchedulingParameter.CONTAINERDATA.value: [[0, 0, 2, [1], []]],
            ContainerSchedulingParameter.BAYGROUPS.value: [],
        }
        model = build_qubo_model(
            problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
            qubo_model_name=QUBOModelName.CONTAINERSCHEDULINGQUBO,
            model_parameters=parameters,
        )
        self.assertEqual(model.evaluate({})[1], [1, 0, 0])

    def test_vehicle_routing_qubo_zero_distances_still_penalize_empty_vehicle(self):
        parameters = {
            VehicleRoutingParameter.DISTANCEMATRIX.value: np.zeros((5, 5)),
            VehicleRoutingParameter.NUMVEHICLES.value: 3,
            VehicleRoutingParameter.VEHICLECAPACITY.value: 2,
        }
        model = build_qubo_model(
            problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
            qubo_model_name=QUBOModelName.VEHICLEROUTINGQUBO,
            model_parameters=parameters,
        )
        chosen = {(1, 0, 0), (2, 0, 1), (3, 1, 0), (4, 1, 1)}
        sample = {
            f"x_{i}_{j}_{k}": int((i, j, k) in chosen)
            for i in range(1, 5)
            for j in range(3)
            for k in range(2)
        }
        self.assertEqual(model.evaluate(sample)[1], [0, 0, 0, 1])
        self.assertGreater(model.bqm.energy(sample), 0)


if __name__ == "__main__":
    unittest.main()
