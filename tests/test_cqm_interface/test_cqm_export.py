import unittest
from qubo_library.build.cqm_builder import build_cqm_model

from qubo_library.enums.modelnames import CQMModelName
from qubo_library.enums.problemnames import ProblemName
from qubo_library.enums.parameters import ContainerSchedulingParameter, MaximumIndependentSetParameter, MaximumCutParameter
from qubo_library.enums.parameters import PortfolioOptimizationParameter, VehicleRoutingParameter

from qubo_library.interface.exporter import export_cqm_model, export_problem
import numpy as np

class TestCQMExport(unittest.TestCase):

    def test_container_scheduling_cqm_export(self):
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
        model = build_cqm_model(problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
                                cqm_model_name=CQMModelName.CONTAINERSCHEDULINGCQM,
                                model_parameters=model_parameters)
        identifier = export_problem(problem=model, filename="container_scheduling_test", path="tests/output")
        export_cqm_model(cqm_model=model,
                         filename="container_scheduling_cqm_test",
                         unique_problem_identifier=identifier,
                         path="tests/output")

    def test_independent_set_mip_export(self):
        adjacency_matrix = np.random.random(size=(5,5))
        model_parameters = {MaximumIndependentSetParameter.ADJACENCYMATRIX.value: adjacency_matrix}
        model = build_cqm_model(problem_name=ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
                                 cqm_model_name=CQMModelName.MAXIMUMINDEPENDENTSETCQM, 
                                 model_parameters=model_parameters)
        identifier = export_problem(problem=model, filename="independent_set_test", path="tests/output")
        export_cqm_model(cqm_model=model, 
                          filename="independent_set_cqm_test",
                           unique_problem_identifier=identifier, 
                          path="tests/output")
        
    def test_vehicle_routing_cqm_export(self):
        distance_matrix = np.random.random(size=(5,5))
        num_vehicles = 2
        vehicle_capacity = 10
        model_parameters = {VehicleRoutingParameter.DISTANCEMATRIX.value: distance_matrix,
                            VehicleRoutingParameter.NUMVEHICLES.value: num_vehicles,
                            VehicleRoutingParameter.VEHICLECAPACITY.value: vehicle_capacity}
        model = build_cqm_model(problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
                                 cqm_model_name=CQMModelName.VEHICLEROUTINGCQM, 
                                 model_parameters=model_parameters)
        identifier = export_problem(problem=model, filename="vehicle_routing_test", path="tests/output")
        export_cqm_model(cqm_model=model, 
                          filename="vehicle_routing_cqm_test",
                           unique_problem_identifier=identifier, 
                          path="tests/output")

    def test_portfolio_optimization_cqm_export(self):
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
        model = build_cqm_model(problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
                                cqm_model_name=CQMModelName.PORTFOLIOOPTIMIZATIONCQM,
                                model_parameters=model_parameters)
        identifier = export_problem(problem=model, filename="portfolio_cqm_problem_test", path="tests/output")
        export_cqm_model(cqm_model=model,
                         filename="portfolio_cqm_test",
                         unique_problem_identifier=identifier,
                         path="tests/output")
if __name__ == '__main__':
    unittest.main()