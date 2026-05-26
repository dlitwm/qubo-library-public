import unittest
from qubo_library.build.qubo_builder import build_qubo_model

from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.enums.problemnames import ProblemName
from qubo_library.enums.parameters import ContainerSchedulingParameter, MaximumIndependentSetParameter, MaximumCutParameter
from qubo_library.enums.parameters import PortfolioOptimizationParameter, VehicleRoutingParameter

from qubo_library.interface.exporter import export_problem, export_qubo_model
import numpy as np


class TestQuboExport(unittest.TestCase):

    def test_container_scheduling_qubo_export(self):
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
        model = build_qubo_model(problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
                                 qubo_model_name=QUBOModelName.CONTAINERSCHEDULINGQUBO,
                                 model_parameters=model_parameters,
                                 penalty_factors=penalty_factors)
        identifier = export_problem(problem=model, filename="container_scheduling_test", path="tests/output")
        export_qubo_model(qubo_model=model, 
                          filename="container_scheduling_qubo_test", 
                          unique_problem_identifier=identifier, 
                          path="tests/output")        

    def test_independent_set_qubo_export(self):
        #penalty_factors = [1000]
        penalty_factors = None
        adjacency_matrix = np.random.random(size=(5,5))
        model_parameters = {MaximumIndependentSetParameter.ADJACENCYMATRIX.value: adjacency_matrix}
        model = build_qubo_model(problem_name=ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
                                 qubo_model_name=QUBOModelName.MAXIMUMINDEPENDENTSETQUBO, 
                                 model_parameters=model_parameters,
                                 penalty_factors=penalty_factors)
        identifier = export_problem(problem=model, filename="independent_set_test", path="tests/output")
        export_qubo_model(qubo_model=model, 
                          filename="independent_set_qubo_test",
                           unique_problem_identifier=identifier, 
                          path="tests/output")
        
    def test_maximum_cut_qubo_export(self):
        #penalty_factors = []
        penalty_factors = None
        weighted_adjacency_matrix = 100*np.random.random(size=(10,10))
        model_parameters = {MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: weighted_adjacency_matrix}
        model = build_qubo_model(problem_name=ProblemName.MAXIMUMCUTPROBLEM,
                                 qubo_model_name=QUBOModelName.MAXIMUMCUTQUBO, 
                                 model_parameters=model_parameters,
                                 penalty_factors=penalty_factors)
        identifier = export_problem(problem=model, filename="maximum_cut_test", path="tests/output")
        export_qubo_model(qubo_model=model, 
                          filename="maximum_cut_qubo_test", 
                          unique_problem_identifier=identifier, 
                          path="tests/output")
        
    def test_portfolio_optimization_qubo_export(self):
        weights_values = {0: {0: [10, 5], 1: [20, 10]}, 
                          1: {0: [5, 2], 1: [10, 3]},
                          2: {0: [150, 50], 1: [400, 100]}}
        budget = 415
        verbund = [[0, 1]]
        leistungsabschlag = {(0, 1): 0}
    
        #penalty_factors = [10000, 10000, 10000]
        penalty_factors = None

        model_parameters = {PortfolioOptimizationParameter.WEIGHTSVALUES.value: weights_values,
                            PortfolioOptimizationParameter.BUDGET.value: budget,
                            PortfolioOptimizationParameter.VERBUND.value: verbund,
                            PortfolioOptimizationParameter.LEISTUNGSABSCHLAG.value: leistungsabschlag}
        model = build_qubo_model(problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
                                 qubo_model_name=QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO, 
                                 model_parameters=model_parameters,
                                 penalty_factors=penalty_factors)   
        identifier = export_problem(problem=model, filename="portfolio_test", path="tests/output")     
        export_qubo_model(qubo_model=model, 
                          filename="portfolio_qubo_test", 
                          unique_problem_identifier=identifier, 
                          path="tests/output")
                
    def test_vehicle_routing_qubo_export(self):
        #penalty_factors = [1000, 1000, 1000, 1000]
        penalty_factors = None
        distance_matrix = 100*np.random.random(size=(5, 5))
        model_parameters = {VehicleRoutingParameter.DISTANCEMATRIX.value: distance_matrix,
                            VehicleRoutingParameter.NUMVEHICLES.value: 2,
                            VehicleRoutingParameter.VEHICLECAPACITY.value: 3}
        model = build_qubo_model(problem_name=ProblemName.VEHICLEROUTINGPROBLEM,   
                                 qubo_model_name=QUBOModelName.VEHICLEROUTINGQUBO, 
                                 model_parameters=model_parameters,
                                 penalty_factors=penalty_factors)
        identifier = export_problem(problem=model, filename="vehicle_routing_test", path="tests/output")
        export_qubo_model(qubo_model=model, 
                          filename="vehicle_routing_qubo_test", 
                          unique_problem_identifier=identifier, 
                          path="tests/output")
        

if __name__ == '__main__':
    unittest.main()