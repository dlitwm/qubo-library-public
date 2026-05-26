import unittest
from qubo_library.build.mip_builder import build_mip_model
from qubo_library.build.qubo_builder import build_qubo_model
from qubo_library.enums.modelnames import MIPModelName, QUBOModelName
from qubo_library.enums.problemnames import ProblemName

from qubo_library.enums.parameters import ContainerSchedulingParameter
from qubo_library.benchmark.instance_generator import generate_random_container_scheduling_instance, generate_random_independent_set_instance, generate_random_maximum_cut_instance, generate_random_vehicle_routing_instance, generate_random_portfolio_optimization_instance
from qubo_library.solve.mip_solvers.gurobi_solver import GurobiSolver
from qubo_library.solve.qubo_solvers.gurobi_qubo_solver import GurobiQUBOSolver
from qubo_library.solve.qubo_solvers.simulated_annealing_solver import SimulatedAnnealingSolver


class TestModelVerfication(unittest.TestCase):

    def test_independent_set_verification(self):
        """
        Test that qubo and mip return the same value when both solved to optimality.
        """        
        instance = generate_random_independent_set_instance(20)
        mip = build_mip_model(problem_name=ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
                              mip_model_name=MIPModelName.MAXIMUMINDEPENDENTSETMIP,
                              model_parameters=instance)
        mip_solver = GurobiSolver()
        mip_solver.solve(mip)
        val = mip_solver.last_run_value
        
        qubo = build_qubo_model(problem_name=ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
                                qubo_model_name=QUBOModelName.MAXIMUMINDEPENDENTSETQUBO,
                                model_parameters=instance)
                                #penalty_factors=[10])
        qubo_solver = GurobiQUBOSolver()
        sol = qubo_solver.solve(qubo)
        val_q = qubo.get_problem_value(sol)
        
        sa_solver = SimulatedAnnealingSolver()
        val_q_sa = sa_solver.solve(qubo)
        print(f"SA: {qubo.get_problem_value(val_q_sa)}, GURQ: {val_q}, GUROBI: {val}")
        
        self.assertEqual(round(val, 6), round(val_q, 6))
        

    def test_max_cut_verification(self):
        """
        Test that qubo and mip return the same value when both solved to optimality.
        """        
        instance = generate_random_maximum_cut_instance(20)
        mip = build_mip_model(problem_name=ProblemName.MAXIMUMCUTPROBLEM,
                              mip_model_name=MIPModelName.MAXIMUMCUTMIP,
                              model_parameters=instance)
        mip_solver = GurobiSolver()
        mip_solver.solve(mip)
        val = mip_solver.last_run_value
        
        qubo = build_qubo_model(problem_name=ProblemName.MAXIMUMCUTPROBLEM,
                                qubo_model_name=QUBOModelName.MAXIMUMCUTQUBO,
                                model_parameters=instance)
                                #penalty_factors=[])
        qubo_solver = GurobiQUBOSolver()
        sol = qubo_solver.solve(qubo)
        val_q = qubo.get_problem_value(sol)
        
        sa_solver = SimulatedAnnealingSolver()
        val_q_sa = sa_solver.solve(qubo)
        print(f"SA: {qubo.get_problem_value(val_q_sa)}, GURQ: {val_q}, GUROBI: {val}")
        
        self.assertEqual(round(val, 6), round(val_q, 6))
        

    def test_vehicle_routing_verification(self):
        """
        Test that qubo and mip return the same value when both solved to optimality.
        """        
        instance = generate_random_vehicle_routing_instance(7, 2, 4)
        print("\n")
        print(instance["distance_matrix"])
        
        mip = build_mip_model(problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
                              mip_model_name=MIPModelName.VEHICLEROUTINGMIP,
                              model_parameters=instance)
        mip_solver = GurobiSolver()
        sol = mip_solver.solve(mip)
        print(sol)
        val = mip_solver.last_run_value
        
        qubo = build_qubo_model(problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
                                qubo_model_name=QUBOModelName.VEHICLEROUTINGQUBO,
                                model_parameters=instance)
                                #penalty_factors=[100 for _ in range(4)])
        qubo_solver = GurobiQUBOSolver()
        sol = qubo_solver.solve(qubo)
        print(sol)
        val_q = qubo.get_problem_value(sol)
        
        sa_solver = SimulatedAnnealingSolver()
        val_q_sa = sa_solver.solve(qubo)
        print(f"SA: {qubo.get_problem_value(val_q_sa)}, GURQ: {val_q}, GUROBI: {val}")
        
        self.assertEqual(round(val, 6), round(val_q, 6))

    def test_container_scheduling_verification(self):
        """
        Test that qubo and mip return the same value when both solved to optimality.
        """        
        max_attempts = 10
        instance = None
        val = None
        for _ in range(max_attempts):
            candidate_instance = generate_random_container_scheduling_instance(5, 20, 3)

            mip = build_mip_model(problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
                                  mip_model_name=MIPModelName.CONTAINERSCHEDULINGMIP,
                                  model_parameters=candidate_instance)
            mip_solver = GurobiSolver()
            sol = mip_solver.solve(mip)
            print(sol)
            val = mip_solver.last_run_value

            if val is not None:
                instance = candidate_instance
                break

        self.assertIsNotNone(val, f"Could not generate a feasible container scheduling instance in {max_attempts} attempts.")
        
        qubo = build_qubo_model(problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
                                qubo_model_name=QUBOModelName.CONTAINERSCHEDULINGQUBO,
                                model_parameters=instance)
                                #penalty_factors=[100 for _ in range(3)])
        qubo_solver = GurobiQUBOSolver()
        sol = qubo_solver.solve(qubo)
        print(sol)
        val_q = qubo.get_problem_value(sol)
        
        sa_solver = SimulatedAnnealingSolver(num_reads=2500)
        val_q_sa = sa_solver.solve(qubo)
        print(f"SA: {qubo.get_problem_value(val_q_sa)}, GURQ: {val_q}, GUROBI: {val}")
        
        self.assertEqual(round(val, 6), round(val_q, 6))        

    def test_portfolio_optimization_verification(self):
        """
        Test that qubo and mip return the same value when both solved to optimality.
        """        
        instance = {'weights_values': {0: {0: [32, 12], 1: [64, 24], 2: [96, 36]}, 
                                       1: {0: [30, 3], 1: [60, 6], 2: [90, 9]}, 
                                       2: {0: [81, 22], 1: [162, 44], 2: [243, 66]}, 
                                       3: {0: [176, 18], 1: [352, 36], 2: [528, 54]}}, 
                    'budget': 491, 
                    'verbund': [(0, 1), (1, 2), (2, 3)], 
                    'leistungsabschlag': {(2, 0): 0.2, (1, 2): 0.2}}
        #instance = {'weights_values': {0: {0: [32, 11], 1: [64, 22], 2: [96, 30]}, 
        #                               1: {0: [176, 12], 1: [352, 40], 2: [528, 51]}}, 
        #            'budget': 491, 
        #            'verbund': [(0, 1)], 
        #            'leistungsabschlag': {(1, 0): 0.3}}
        mip = build_mip_model(problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
                                mip_model_name=MIPModelName.PORTFOLIOOPTIMIZATIONMIP,
                                model_parameters=instance)
        print(mip._weights_values)
        mip_solver = GurobiSolver()
        sol_mip = mip_solver.solve(mip)
        val = mip_solver.last_run_value
        
        qubo = build_qubo_model(problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
                                qubo_model_name=QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO,
                                model_parameters=instance)
                                #penalty_factors=[10000 for _ in range(3)])
        qubo_solver = GurobiQUBOSolver()
        sol_qubo = qubo_solver.solve(qubo)
        val_q = qubo.get_problem_value(sol_qubo)
        
        sa_solver = SimulatedAnnealingSolver(num_reads=2500)
        val_q_sa = sa_solver.solve(qubo)
        print(f"SA: {qubo.get_problem_value(val_q_sa)}, GURQ: {val_q}, GUROBI: {val}")
        print(f"FEASIBILITY:{sum(qubo.evaluate(sol_qubo)[1])}")
        print(f"QUBO-CONSTANT: {qubo.qubo_constant}")
        print(f"MIP-SOL: {sol_mip}")
        print(f"QUBO-SOL: {sol_qubo}")
        self.assertEqual(round(val, 6), round(val_q, 6))  
        for _ in range(5):
            instance = generate_random_portfolio_optimization_instance(4, 3)
            
            print(instance)
            mip = build_mip_model(problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
                                mip_model_name=MIPModelName.PORTFOLIOOPTIMIZATIONMIP,
                                model_parameters=instance)
            mip_solver = GurobiSolver()
            sol_mip = mip_solver.solve(mip)
            val = mip_solver.last_run_value
            
            qubo = build_qubo_model(problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
                                    qubo_model_name=QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO,
                                    model_parameters=instance)
                                    #penalty_factors=[10000 for _ in range(3)])
            qubo_solver = GurobiQUBOSolver()
            sol_qubo = qubo_solver.solve(qubo)
            val_q = qubo.get_problem_value(sol_qubo)
            
            sa_solver = SimulatedAnnealingSolver(num_reads=2500)
            val_q_sa = sa_solver.solve(qubo)
            print(f"SA: {qubo.get_problem_value(val_q_sa)}, GURQ: {val_q}, GUROBI: {val}")
            print(f"FEASIBILITY:{sum(qubo.evaluate(sol_qubo)[1])}")
            print(f"QUBO-CONSTANT: {qubo.qubo_constant}")
            print(f"MIP-SOL: {sol_mip}")
            print(f"QUBO-SOL: {sol_qubo}")
            self.assertEqual(round(val, 6), round(val_q, 6))  
if __name__ == '__main__':
    unittest.main()