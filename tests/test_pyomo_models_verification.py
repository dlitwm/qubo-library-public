import random
import unittest

import numpy as np
from scipy.sparse import coo_matrix

import qubo_library.legacy.gurobi_solver
import qubo_library.legacy.mip_models.container_scheduling_mip
import qubo_library.legacy.mip_models.general_qubo_mip
import qubo_library.legacy.mip_models.maximum_cut_mip
import qubo_library.legacy.mip_models.maximum_independent_set_mip
import qubo_library.legacy.mip_models.portfolio_optimization_mip
import qubo_library.legacy.mip_models.vehicle_routing_mip
import qubo_library.model.mip_models.container_scheduling_mip
import qubo_library.model.mip_models.general_qubo_mip
import qubo_library.model.mip_models.maximum_cut_mip
import qubo_library.model.mip_models.maximum_independent_set_mip
import qubo_library.model.mip_models.portfolio_optimization_mip
import qubo_library.model.mip_models.vehicle_routing_mip
import qubo_library.solve.mip_solvers.gurobi_solver


class TestMaximumIndependentSetPyomoModel(unittest.TestCase):

    def test_maximum_independent_set_mip(self):
        # Create an instance of the model
        n = 20

        for _ in range(5):
            adjacency_matrix = np.random.randint(0, 2, (n, n))
            for i in range(n):
                adjacency_matrix[i, i] = 0
            for i, j in zip(*np.where(adjacency_matrix)):
                if random.random() < 0.2:
                    adjacency_matrix[i, j] = 0

            gurobi_model = qubo_library.legacy.mip_models.maximum_independent_set_mip.MaximumIndependentSetMIPModel(
                adjacency_matrix
            )
            pyomo_model = qubo_library.model.mip_models.maximum_independent_set_mip.MaximumIndependentSetMIPModel(
                adjacency_matrix
            )

            # Solve the model using pyomo_solver
            pyomo_solver = qubo_library.solve.mip_solvers.gurobi_solver.GurobiSolver()
            pyomo_solution = pyomo_solver.solve(pyomo_model)

            # solve_the model using gurobi_solver
            solver = qubo_library.legacy.gurobi_solver.GurobiSolver()
            solution = solver.solve(gurobi_model)

            # Assert the solution meets the expected criteria
            self.assertEqual(pyomo_solver.last_run_value, solver.last_run_value)
            self.assertIsNotNone(solution)
            self.assertIsNotNone(pyomo_solution)

    def test_maximum_cut_mip(self):
        # Create an instance of the model
        n = 20

        for _ in range(5):
            adjacency_matrix = np.random.randint(0, 100, (n, n))
            for i in range(n):
                adjacency_matrix[i, i] = 0
            for i, j in zip(*np.where(adjacency_matrix)):
                if random.random() < 0.2:
                    adjacency_matrix[i, j] = 0
            gurobi_model = (
                qubo_library.legacy.mip_models.maximum_cut_mip.MaximumCutMIPModel(
                    adjacency_matrix
                )
            )

            pyomo_model = (
                qubo_library.model.mip_models.maximum_cut_mip.MaximumCutMIPModel(
                    adjacency_matrix
                )
            )
            # Solve the model using pyomo_solver
            pyomo_solver = qubo_library.solve.mip_solvers.gurobi_solver.GurobiSolver()
            pyomo_solution = pyomo_solver.solve(pyomo_model)

            # solve_the model using gurobi_solver
            solver = qubo_library.legacy.gurobi_solver.GurobiSolver()
            solution = solver.solve(gurobi_model)

            # Assert the solution meets the expected criteria
            self.assertEqual(pyomo_solver.last_run_value, solver.last_run_value)
            self.assertIsNotNone(solution)
            self.assertIsNotNone(pyomo_solution)

    def test_vehicle_routing_mip(self):
        # Create an instance of the model
        n = 10

        for _ in range(1):
            adjacency_matrix = np.random.randint(1, 100, (n, n))

            num_vehicles = 2
            vehicle_capacity = 6
            gurobi_model = qubo_library.legacy.mip_models.vehicle_routing_mip.VehicleRoutingMIPModel(
                adjacency_matrix, num_vehicles, vehicle_capacity
            )

            pyomo_model = qubo_library.model.mip_models.vehicle_routing_mip.VehicleRoutingMIPModel(
                adjacency_matrix, num_vehicles, vehicle_capacity
            )
            # Solve the model using pyomo_solver
            pyomo_solver = qubo_library.solve.mip_solvers.gurobi_solver.GurobiSolver()
            pyomo_solution = pyomo_solver.solve(pyomo_model)

            # solve_the model using gurobi_solver
            solver = qubo_library.legacy.gurobi_solver.GurobiSolver()
            solution = solver.solve(gurobi_model)

            # Assert the solution meets the expected criteria
            self.assertEqual(pyomo_solver.last_run_value, solver.last_run_value)
            self.assertIsNotNone(solution)
            self.assertIsNotNone(pyomo_solution)

    def test_container_scheduling_mip(self):
        # Create an instance of the model
        n = 10

        for _ in range(1):
            num_bays = 2
            T = 20
            container_data = [
                [0, 10, 3, [1 for _ in range(num_bays)], []],
                [0, 10, 3, [1 for _ in range(num_bays)], []],
                [10, 19, 3, [1 for _ in range(num_bays)], []],
                [10, 19, 3, [1 for _ in range(num_bays)], []],
            ]
            bay_groups = []
            gurobi_model = qubo_library.legacy.mip_models.container_scheduling_mip.ContainerSchedulingMIPModel(
                num_bays, T, container_data, bay_groups
            )

            pyomo_model = qubo_library.model.mip_models.container_scheduling_mip.ContainerSchedulingMIPModel(
                num_bays, T, container_data, bay_groups
            )
            # Solve the model using pyomo_solver
            pyomo_solver = qubo_library.solve.mip_solvers.gurobi_solver.GurobiSolver()
            pyomo_solution = pyomo_solver.solve(pyomo_model)

            # solve_the model using gurobi_solver
            solver = qubo_library.legacy.gurobi_solver.GurobiSolver()
            solution = solver.solve(gurobi_model)

            # Assert the solution meets the expected criteria
            self.assertEqual(pyomo_solver.last_run_value, solver.last_run_value)
            self.assertIsNotNone(solution)
            self.assertIsNotNone(pyomo_solution)

    def test_portfolio_optimization_mip(self):
        # Create an instance of the model

        for _ in range(1):
            weights_values = {
                0: {0: [10, 5], 1: [20, 10]},
                1: {0: [5, 2], 1: [10, 3]},
                2: {0: [150, 50], 1: [400, 100]},
            }
            budget = 10000
            verbund = [[0, 1]]
            leistungsabschlag = {(0, 1): 0.2}
            gurobi_model = qubo_library.legacy.mip_models.portfolio_optimization_mip.PortfolioOptimizationMIPModel(
                weights_values, budget, verbund, leistungsabschlag
            )

            pyomo_model = qubo_library.model.mip_models.portfolio_optimization_mip.PortfolioOptimizationMIPModel(
                weights_values, budget, verbund, leistungsabschlag
            )
            # Solve the model using pyomo_solver
            pyomo_solver = qubo_library.solve.mip_solvers.gurobi_solver.GurobiSolver()
            pyomo_solution = pyomo_solver.solve(pyomo_model)

            # solve_the model using gurobi_solver
            solver = qubo_library.legacy.gurobi_solver.GurobiSolver()
            solution = solver.solve(gurobi_model)

            # Assert the solution meets the expected criteria
            self.assertEqual(pyomo_solver.last_run_value, solver.last_run_value)
            self.assertIsNotNone(solution)
            self.assertIsNotNone(pyomo_solution)

    def test_general_qubo_mip(self):
        # Create an instance of the model
        n = 10

        for _ in range(5):
            qubo_matrix = np.random.randint(-100, 100, (n, n))
            for i, j in zip(*np.where(qubo_matrix)):
                if random.random() < 0.2:
                    qubo_matrix[i, j] = 0
            qubo_matrix_coo = coo_matrix(qubo_matrix)
            qubo_matrix_coo_string = ""
            for i, j, val in zip(
                qubo_matrix_coo.row.tolist(),
                qubo_matrix_coo.col.tolist(),
                qubo_matrix_coo.data.tolist(),
            ):
                qubo_matrix_coo_string += f"{i} {j} {val}\n"
            gurobi_model = (
                qubo_library.legacy.mip_models.general_qubo_mip.GeneralQUBOMIPModel(
                    qubo_matrix_coo_string
                )
            )

            pyomo_model = (
                qubo_library.model.mip_models.general_qubo_mip.GeneralQUBOMIPModel(
                    qubo_matrix_coo_string
                )
            )
            # Solve the model using pyomo_solver
            pyomo_solver = qubo_library.solve.mip_solvers.gurobi_solver.GurobiSolver()
            pyomo_solution = pyomo_solver.solve(pyomo_model)

            # solve_the model using gurobi_solver
            solver = qubo_library.legacy.gurobi_solver.GurobiSolver()
            solution = solver.solve(gurobi_model)

            # Assert the solution meets the expected criteria
            self.assertEqual(pyomo_solver.last_run_value, solver.last_run_value)
            self.assertIsNotNone(solution)
            self.assertIsNotNone(pyomo_solution)


if __name__ == "__main__":
    unittest.main()
