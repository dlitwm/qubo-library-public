import unittest

from qubo_library.build.model_builder import build_model

from qubo_library.build.qubo_builder import build_qubo_model
from qubo_library.enums.modelnames import CQMModelName, MIPModelName, ModelName, QUBOModelName
from qubo_library.enums.problemnames import ProblemName
from qubo_library.enums.parameters import ContainerSchedulingParameter, GeneralQUBOParameter, MaximumIndependentSetParameter, MaximumCutParameter
from qubo_library.enums.parameters import PortfolioOptimizationParameter, VehicleRoutingParameter

import numpy as np

class TestModelBuilder(unittest.TestCase):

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
        build_model(problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
                     model_name=MIPModelName.CONTAINERSCHEDULINGMIP, 
                     model_parameters=model_parameters)

    def test_independent_set_mip_build(self):

        adjacency_matrix = np.random.random(size=(5,5))
        model_parameters = {MaximumIndependentSetParameter.ADJACENCYMATRIX.value: adjacency_matrix,
                            MaximumIndependentSetParameter.NODEWEIGHTS.value: [1 for _ in range(5)]}
        build_model(problem_name=ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
                        model_name=MIPModelName.MAXIMUMINDEPENDENTSETMIP, 
                        model_parameters=model_parameters)
        
    def test_maximum_cut_mip_build(self):
        
        weighted_adjacency_matrix = 100*np.random.random(size=(5,5))
        model_parameters = {MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: weighted_adjacency_matrix}
        build_model(problem_name=ProblemName.MAXIMUMCUTPROBLEM,
                        model_name=MIPModelName.MAXIMUMCUTMIP, 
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
        build_model(problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
                     model_name=MIPModelName.PORTFOLIOOPTIMIZATIONMIP, 
                     model_parameters=model_parameters)        
        
    def test_vehicle_routing_mip_build(self):
        
        distance_matrix = 100*np.random.random(size=(5, 5))
        model_parameters = {VehicleRoutingParameter.DISTANCEMATRIX.value: distance_matrix,
                            VehicleRoutingParameter.NUMVEHICLES.value: 2,
                            VehicleRoutingParameter.VEHICLECAPACITY.value: 3}
        build_model(problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
                     model_name=MIPModelName.VEHICLEROUTINGMIP, 
                     model_parameters=model_parameters)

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
        build_model(problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
                     model_name=QUBOModelName.CONTAINERSCHEDULINGQUBO, 
                     model_parameters=model_parameters, 
                     penalty_factors=penalty_factors)

    def test_container_scheduling_cqm_build(self):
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
        build_model(problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
                    model_name=CQMModelName.CONTAINERSCHEDULINGCQM,
                    model_parameters=model_parameters)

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
        build_model(problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
                    model_name=CQMModelName.PORTFOLIOOPTIMIZATIONCQM,
                    model_parameters=model_parameters)
        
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