import unittest

from qubo_library.interface.importer import import_qubo
from qubo_library.solve.qubo_solvers.leap_hybrid_bqm_solver import LeapHybridBQMSolver
from tests.test_support import requires_external_dwave


@requires_external_dwave
class TestLeapHybridSolver(unittest.TestCase):

    def test_container_scheduling_run(self):
        
        model = import_qubo(problem_path="tests/output", problem_filename="container_scheduling_test", 
                        qubo_path="tests/output", qubo_filename="container_scheduling_qubo_test")
        solver = LeapHybridBQMSolver(time_limit=15)
        solution = solver.solve(model)
        model.evaluate(solution)
        solver.dump_last_solution(path="tests/output")
                        
    def test_independent_set_run(self):
        
        model = import_qubo(problem_path="tests/output", problem_filename="independent_set_test", 
                        qubo_path="tests/output", qubo_filename="independent_set_qubo_test")  
        solver = LeapHybridBQMSolver(time_limit=15)
        solution = solver.solve(model)
        model.evaluate(solution)
        solver.dump_last_solution(path="tests/output")
                                
    def test_maximum_cut_run(self):

        model = import_qubo(problem_path="tests/output", problem_filename="maximum_cut_test", 
                        qubo_path="tests/output", qubo_filename="maximum_cut_qubo_test")       
        solver = LeapHybridBQMSolver(time_limit=15)
        solution = solver.solve(model)
        model.evaluate(solution)
        solver.dump_last_solution(path="tests/output")
                                        
    def test_portfolio_optimization_run(self):

        model = import_qubo(problem_path="tests/output", problem_filename="portfolio_test", 
                        qubo_path="tests/output", qubo_filename="portfolio_qubo_test")  
        solver = LeapHybridBQMSolver(time_limit=15)
        solution = solver.solve(model)
        model.evaluate(solution)
        solver.dump_last_solution(path="tests/output")
                                         
    def test_vehicle_routing_run(self):

        model = import_qubo(problem_path="tests/output", problem_filename="vehicle_routing_test", 
                        qubo_path="tests/output", qubo_filename="vehicle_routing_qubo_test") 
        solver = LeapHybridBQMSolver(time_limit=15)        
        solution = solver.solve(model)
        model.evaluate(solution)
        solver.dump_last_solution(path="tests/output")
                        
if __name__ == '__main__':
    unittest.main()