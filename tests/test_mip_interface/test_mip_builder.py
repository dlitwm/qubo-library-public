import unittest
from qubo_library.build.mip_builder import build_mip_model

from qubo_library.enums.modelnames import MIPModelName
from qubo_library.enums.problemnames import ProblemName
from qubo_library.enums.parameters import ContainerSchedulingParameter, MaximumIndependentSetParameter, MaximumCutParameter
from qubo_library.enums.parameters import PortfolioOptimizationParameter, VehicleRoutingParameter

import numpy as np

class TestMIPBuilder(unittest.TestCase):

    def test_container_scheduling_mip_build(self):
        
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
        build_mip_model(problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
                        mip_model_name=MIPModelName.CONTAINERSCHEDULINGMIP, 
                        model_parameters=model_parameters)

    def test_independent_set_mip_build(self):

        adjacency_matrix = np.random.random(size=(5,5))
        model_parameters = {MaximumIndependentSetParameter.ADJACENCYMATRIX.value: adjacency_matrix,
                            MaximumIndependentSetParameter.NODEWEIGHTS.value: [1 for _ in range(5)]}
        build_mip_model(problem_name=ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
                        mip_model_name=MIPModelName.MAXIMUMINDEPENDENTSETMIP, 
                        model_parameters=model_parameters)
        
    def test_maximum_cut_mip_build(self):
        
        weighted_adjacency_matrix = 100*np.random.random(size=(5,5))
        model_parameters = {MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: weighted_adjacency_matrix}
        build_mip_model(problem_name=ProblemName.MAXIMUMCUTPROBLEM,
                        mip_model_name=MIPModelName.MAXIMUMCUTMIP, 
                        model_parameters=model_parameters)

        
    def test_portfolio_optimization_mip_build(self):

        weights_values = {0: {0: [10, 5], 1: [20, 10]}, 
                          1: {0: [5, 2], 1: [10, 3]},
                          2: {0: [150, 50], 1: [400, 100]}}
        budget = 10000
        verbund = [[0, 1]]
        leistungsabschlag = {(0, 1): 0.2}
        model_parameters = {PortfolioOptimizationParameter.WEIGHTSVALUES.value: weights_values,
                            PortfolioOptimizationParameter.BUDGET.value: budget,
                            PortfolioOptimizationParameter.VERBUND.value: verbund,
                            PortfolioOptimizationParameter.LEISTUNGSABSCHLAG.value: leistungsabschlag}
        build_mip_model(problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
                         mip_model_name=MIPModelName.PORTFOLIOOPTIMIZATIONMIP, 
                         model_parameters=model_parameters)        
        
    def test_vehicle_routing_mip_build(self):
        
        distance_matrix = 100*np.random.random(size=(5, 5))
        model_parameters = {VehicleRoutingParameter.DISTANCEMATRIX.value: distance_matrix,
                            VehicleRoutingParameter.NUMVEHICLES.value: 2,
                            VehicleRoutingParameter.VEHICLECAPACITY.value: 3}
        build_mip_model(problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
                        mip_model_name=MIPModelName.VEHICLEROUTINGMIP, 
                        model_parameters=model_parameters)

        

if __name__ == '__main__':
    unittest.main()