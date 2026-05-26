import gurobipy as gp
from qubo_library.model.mip_models.mip_model import MIPModel
import time

from qubo_library.solve.solver import Solver
from qubo_library.enums.solvernames import SolverName

class GurobiSolver(Solver):
    """
    Solves a MIPModel with Gurobi.
    """   

    def __init__(self, **kwargs):
        
        super().__init__(solver_name=SolverName.GUROBISOLVER, solver_type='MIP')
                
        self._time_limit = kwargs.get('time_limit', 0)
        

    def solve(self, model: MIPModel):
        """
        Solve method of solver.

        Parameters
        ----------
        model : MIPModel
            The model to be solved.

        Returns
        -------
        dict
            The solution to the problem in the form {varname: value} where varname is the value of the variable
            and value is its value.
        """        

        self._last_run_problem_instance_id = model.problem_instance_id
        self._last_run_model_instance_id = model.model_instance_id    
        self._last_run_problem_name = model.problem_name
        self._last_run_solver_settings = {"time_limit": self._time_limit}    
        
        if self._time_limit > 0:
            model.mip.setParam('TimeLimit', self._time_limit)
        model.mip.setParam("LogFile", f"qubo_library/solve/mip/temp/PID_{model.problem_instance_id}-MID_{model.model_instance_id}_GurobiLog")
        tic = time.perf_counter()
        model.mip.optimize()
        self._last_run_runtime = time.perf_counter() - tic 
        
        self._last_run_solution = {var.VarName: var.X for var in model.mip.getVars()}
        self._last_run_value = model.mip.getAttr('ObjVal')
        
        return self._last_run_solution
    

    def set_time_limit(self, time_limit: int):
        """
        Setter for time_limit parameter.

        Parameters
        ----------
        time_limit : int
            Time limit for Gurobi.
        """        
        self._time_limit = time_limit
            


