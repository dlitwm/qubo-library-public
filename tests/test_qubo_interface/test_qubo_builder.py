import unittest
from qubo_library.build.qubo_builder import build_qubo_model

from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.enums.problemnames import ProblemName
from qubo_library.enums.parameters import ContainerSchedulingParameter, MaximumIndependentSetParameter, MaximumCutParameter
from qubo_library.enums.parameters import PortfolioOptimizationParameter, VehicleRoutingParameter, GeneralQUBOParameter

import numpy as np

class TestQuboBuilder(unittest.TestCase):

    def test_container_scheduling_qubo_build(self):
        num_bays = 2 
        T = 20
        container_data = [[0, 10, 3, [1 for _ in range(num_bays)], []], 
                          [0, 10, 3, [1 for _ in range(num_bays)], []], 
                          [10, 19, 3, [1 for _ in range(num_bays)], []], 
                          [10, 19, 3, [1 for _ in range(num_bays)], []]]
        bay_groups = []
        model_parameters = {ContainerSchedulingParameter.NUMBAYS.value: num_bays,
                            ContainerSchedulingParameter.T.value: T,
                            ContainerSchedulingParameter.CONTAINERDATA.value: container_data,
                            ContainerSchedulingParameter.BAYGROUPS.value: bay_groups} 
        #penalty_factors = [1000, 1000, 1000]
        penalty_factors = None
        build_qubo_model(problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
                         qubo_model_name=QUBOModelName.CONTAINERSCHEDULINGQUBO, 
                         model_parameters=model_parameters, 
                         penalty_factors=penalty_factors)

    def test_independent_set_qubo_build(self):
        #penalty_factors = [1000]
        penalty_factors = None
        adjacency_matrix = np.random.random(size=(5,5))
        model_parameters = {MaximumIndependentSetParameter.ADJACENCYMATRIX.value: adjacency_matrix}
        build_qubo_model(problem_name=ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
                         qubo_model_name=QUBOModelName.MAXIMUMINDEPENDENTSETQUBO,  
                         model_parameters=model_parameters, 
                         penalty_factors=penalty_factors)
        
    def test_maximum_cut_qubo_build(self):
        penalty_factors = None
        weighted_adjacency_matrix = 100*np.random.random(size=(5,5))
        model_parameters = {MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: weighted_adjacency_matrix}
        build_qubo_model(problem_name=ProblemName.MAXIMUMCUTPROBLEM,
                         qubo_model_name=QUBOModelName.MAXIMUMCUTQUBO, 
                         model_parameters=model_parameters, 
                         penalty_factors=penalty_factors)

        
    def test_portfolio_optimization_qubo_build(self):
        #penalty_factors = [1000, 1000, 1000]
        penalty_factors = None
        weights_values = {0: {0: [10, 5], 1: [20, 10]}, 
                          1: {0: [5, 2], 1: [10, 3]},
                          2: {0: [150, 50], 1: [400, 100]}}
        budget = 10000
        verbund = [[0, 1]]
        leistungsabschlag = {(0, 1): 1}
        model_parameters = {PortfolioOptimizationParameter.WEIGHTSVALUES.value: weights_values,
                            PortfolioOptimizationParameter.BUDGET.value: budget,
                            PortfolioOptimizationParameter.VERBUND.value: verbund,
                            PortfolioOptimizationParameter.LEISTUNGSABSCHLAG.value: leistungsabschlag}
        build_qubo_model(problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
                         qubo_model_name=QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO, 
                         model_parameters=model_parameters, 
                         penalty_factors=penalty_factors)        
        
    def test_vehicle_routing_qubo_build(self):
        #penalty_factors = [1000, 1000, 1000, 1000]
        penalty_factors = None
        distance_matrix = 100*np.random.random(size=(5, 5))
        model_parameters = {VehicleRoutingParameter.DISTANCEMATRIX.value: distance_matrix,
                            VehicleRoutingParameter.NUMVEHICLES.value: 2,
                            VehicleRoutingParameter.VEHICLECAPACITY.value: 3}
        build_qubo_model(problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
                         qubo_model_name=QUBOModelName.VEHICLEROUTINGQUBO, 
                         model_parameters=model_parameters,
                         penalty_factors=penalty_factors)

    def test_general_qubo_build(self):
        #penalty_factors = []
        penalty_factors = None
        with open('tests/input/tmp0.coo') as f:
            coo = f.read()

        model_parameters = {GeneralQUBOParameter.QUBOMATRIX.value: coo}
        build_qubo_model(problem_name=ProblemName.GENERALQUBOPROBLEM,
                         qubo_model_name=QUBOModelName.GENERALQUBO, 
                         model_parameters=model_parameters,
                         penalty_factors=penalty_factors)        

if __name__ == '__main__':
    unittest.main()