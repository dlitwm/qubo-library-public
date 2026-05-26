import unittest


from qubo_library.build.model_builder import build_model

from qubo_library.enums.modelnames import CQMModelName, MIPModelName, QUBOModelName
from qubo_library.enums.problemnames import ProblemName
from qubo_library.enums.parameters import ContainerSchedulingParameter, MaximumIndependentSetParameter, MaximumCutParameter
from qubo_library.enums.parameters import PortfolioOptimizationParameter, VehicleRoutingParameter

from qubo_library.interface.exporter import export_model, export_problem
import numpy as np


class TestExport(unittest.TestCase):

    def test_container_scheduling_mip_export(self):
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

        model_mip = build_model(problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
                                 model_name=MIPModelName.CONTAINERSCHEDULINGMIP,
                                 model_parameters=model_parameters)
        penalty_factors = None
        model_qubo = build_model(problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
                                 model_name=QUBOModelName.CONTAINERSCHEDULINGQUBO,
                                    model_parameters=model_parameters,
                                    penalty_factors=penalty_factors)
        model_cqm = build_model(problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
                    model_name=CQMModelName.CONTAINERSCHEDULINGCQM,
                    model_parameters=model_parameters)
        identifier = export_problem(problem=model_mip, filename="container_scheduling_test", path="tests/output")
        export_model(model=model_mip, 
                     filename="container_scheduling_mip_test", 
                     unique_problem_identifier=identifier, 
                     path="tests/output")        
        export_model(model=model_qubo, 
                     filename="container_scheduling_qubo_test",
                        unique_problem_identifier=identifier,
                        path="tests/output")
        export_model(model=model_cqm,
                 filename="container_scheduling_cqm_test",
                 unique_problem_identifier=identifier,
                 path="tests/output")

    def test_independent_set_mip_export(self):

        adjacency_matrix = np.random.random(size=(5,5))
        model_parameters = {MaximumIndependentSetParameter.ADJACENCYMATRIX.value: adjacency_matrix}
        model_mip = build_model(problem_name=ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
                                 model_name=MIPModelName.MAXIMUMINDEPENDENTSETMIP, 
                                 model_parameters=model_parameters)
        penalty_factors = None
        model_qubo = build_model(problem_name=ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
                                 model_name=QUBOModelName.MAXIMUMINDEPENDENTSETQUBO,
                                    model_parameters=model_parameters,
                                    penalty_factors=penalty_factors)
        model_cqm = build_model(problem_name=ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
                                    model_name=CQMModelName.MAXIMUMINDEPENDENTSETCQM,
                                    model_parameters=model_parameters)
        identifier = export_problem(problem=model_mip, filename="independent_set_test", path="tests/output")
        export_model(model=model_mip, 
                     filename="independent_set_mip_test",
                           unique_problem_identifier=identifier, 
                          path="tests/output")
        export_model(model=model_qubo,
                        filename="independent_set_qubo_test",
                        unique_problem_identifier=identifier,
                        path="tests/output")
        export_model(model=model_cqm,
                        filename="independent_set_cqm_test",
                        unique_problem_identifier=identifier,
                        path="tests/output")
    def test_maximum_cut_mip_export(self):

        weighted_adjacency_matrix = 100*np.random.random(size=(5,5))
        model_parameters = {MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: weighted_adjacency_matrix}
        model_mip = build_model(problem_name=ProblemName.MAXIMUMCUTPROBLEM,
                                 model_name=MIPModelName.MAXIMUMCUTMIP, 
                                 model_parameters=model_parameters)
        penalty_factors = None
        model_qubo = build_model(problem_name=ProblemName.MAXIMUMCUTPROBLEM,
                                 model_name=QUBOModelName.MAXIMUMCUTQUBO,
                                    model_parameters=model_parameters,
                                    penalty_factors=penalty_factors)
        identifier = export_problem(problem=model_mip, filename="maximum_cut_test", path="tests/output")
        export_model(model=model_mip, 
                     filename="maximum_cut_mip_test", 
                          unique_problem_identifier=identifier, 
                          path="tests/output")
        export_model(model=model_qubo,
                        filename="maximum_cut_qubo_test",
                        unique_problem_identifier=identifier,
                        path="tests/output")
        
        
    def test_portfolio_optimization_mip_export(self):

        weights_values = {0: {0: [10, 5], 1: [20, 10]}, 
                          1: {0: [5, 2], 1: [10, 3]},
                          2: {0: [150, 50], 1: [400, 100]}}
        budget = 415
        verbund = [[0, 1]]
        leistungsabschlag = {(0, 1): 0}
        model_parameters = {PortfolioOptimizationParameter.WEIGHTSVALUES.value: weights_values,
                            PortfolioOptimizationParameter.BUDGET.value: budget,
                            PortfolioOptimizationParameter.VERBUND.value: verbund,
                            PortfolioOptimizationParameter.LEISTUNGSABSCHLAG.value: leistungsabschlag}
        model_mip = build_model(problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
                            model_name=MIPModelName.PORTFOLIOOPTIMIZATIONMIP,
                            model_parameters=model_parameters)
        penalty_factors = None
        model_qubo = build_model(problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
                                model_name=QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO,
                                model_parameters=model_parameters,
                                penalty_factors=penalty_factors)
        identifier = export_problem(problem=model_mip, filename="portfolio_test", path="tests/output")
        export_model(model=model_mip,
                     filename="portfolio_mip_test",
                     unique_problem_identifier=identifier,
                     path="tests/output")
        export_model(model=model_qubo,
                     filename="portfolio_qubo_test",
                        unique_problem_identifier=identifier,
                        path="tests/output")
                
    def test_vehicle_routing_mip_export(self):

        distance_matrix = 100*np.random.random(size=(5, 5))
        model_parameters = {VehicleRoutingParameter.DISTANCEMATRIX.value: distance_matrix,
                            VehicleRoutingParameter.NUMVEHICLES.value: 2,
                            VehicleRoutingParameter.VEHICLECAPACITY.value: 4}
        model = build_model(problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
                             model_name=MIPModelName.VEHICLEROUTINGMIP,
                             model_parameters=model_parameters)
        penalty_factors = None
        model_qubo = build_model(problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
                                 model_name=QUBOModelName.VEHICLEROUTINGQUBO,
                                    model_parameters=model_parameters,
                                    penalty_factors=penalty_factors)
        model_cqm = build_model(problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
                                    model_name=CQMModelName.VEHICLEROUTINGCQM,
                                    model_parameters=model_parameters)
        model_cqm_binary = build_model(problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
                                    model_name=CQMModelName.VEHICLEROUTINGBINARYCQM,
                                    model_parameters=model_parameters)
        identifier = export_problem(problem=model, filename="vehicle_routing_test", path="tests/output")
        export_model(model=model,
                     filename="vehicle_routing_mip_test",
                     unique_problem_identifier=identifier,
                     path="tests/output")
        export_model(model=model_qubo,
                        filename="vehicle_routing_qubo_test",
                            unique_problem_identifier=identifier,
                            path="tests/output")
        export_model(model=model_cqm,
                        filename="vehicle_routing_cqm_test",
                            unique_problem_identifier=identifier,
                            path="tests/output")
        export_model(model=model_cqm_binary,
                        filename="vehicle_routing_binary_cqm_test",
                            unique_problem_identifier=identifier,
                            path="tests/output")
        

if __name__ == '__main__':
    unittest.main()