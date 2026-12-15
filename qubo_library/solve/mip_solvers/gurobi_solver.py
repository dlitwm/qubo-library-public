import math
import os
import time

import pyomo.environ as pyo
import pyomo.opt as pyoopt

from qubo_library.enums.solvernames import SolverName
from qubo_library.model.mip_models.mip_model import MIPModel
from qubo_library.solve.solver import Solver


def _finite_float(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class GurobiSolver(Solver):
    """
    Solves a MIPModel with Gurobi.
    """

    def __init__(self, **kwargs):

        super().__init__(
            solver_name=SolverName.GUROBISOLVER,
            solver_type="MIP",
            title=kwargs.get("title", None),
        )

        self._time_limit = kwargs.get("time_limit", 0)
        self._params = {"time_limit": self._time_limit}
        self.set_params(self._params)

    def solve(self, model: MIPModel, **kwargs):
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
        self._last_run_model = model
        self._last_run_problem_name = model.problem_name
        self._last_run_solver_settings = {"time_limit": self._time_limit}
        self._last_run_termination_condition = None
        self._last_run_information = {}

        solver = pyo.SolverFactory("gurobi")
        if self._time_limit > 0:
            solver.options["TimeLimit"] = self._time_limit

        solver.options["OutputFlag"] = kwargs.get("OutputFlag", 1)

        if kwargs.get("LogFile", True):
            os.makedirs("qubo_library/solve/mip/temp", exist_ok=True)
            solver.options["LogFile"] = (
                f"qubo_library/solve/mip/temp/PID_{model.problem_instance_id}-MID_{model.model_instance_id}_GurobiLog"
            )
        tic = time.perf_counter()
        result = solver.solve(model.mip, tee=True)
        self._last_run_runtime = time.perf_counter() - tic

        condition = result.solver.termination_condition
        status = result.solver.status
        slv = result.solver
        if (
            result.solver.termination_condition
            == pyoopt.TerminationCondition.infeasible
            or result.solver.termination_condition
            == pyoopt.TerminationCondition.unbounded
        ):
            self._last_run_solution = None
            self._last_run_value = None
        elif (
            result.solver.status == pyo.SolverStatus.ok
            or result.solver.status == pyo.SolverStatus.aborted
            or result.solver.status == pyo.SolverStatus.optimal
        ):
            self._last_run_solution = {}
            for var in model.mip.component_objects(pyo.Var, active=True):
                for index in var:
                    self._last_run_solution.update(
                        {var[index].name: pyo.value(var[index])}
                    )
            self._last_run_value = pyo.value(model.mip.objective)
        else:
            self._last_run_solution = None
            self._last_run_value = None
        self._last_run_termination_condition = result.solver.termination_condition
        problem_results = getattr(result, "problem", None)
        self._last_run_information = {
            "solver_status": str(status),
            "termination_condition": str(condition),
            "incumbent_objective": _finite_float(self._last_run_value),
            "mip_gap": _finite_float(getattr(slv, "gap", None)),
            "problem_lower_bound": _finite_float(
                getattr(problem_results, "lower_bound", None)
            ),
            "problem_upper_bound": _finite_float(
                getattr(problem_results, "upper_bound", None)
            ),
        }
        return self._last_run_solution

    @property
    def time_limit(self):
        """
        Getter for time_limit parameter.

        Parameters
        ----------
        time_limit : int
            Time limit for Gurobi.
        """
        return self._time_limit

    @time_limit.setter
    def time_limit(self, time_limit: int):
        self._time_limit = time_limit

    def set_time_limit(self, time_limit: int):
        """
        Setter for time_limit parameter.

        Parameters
        ----------
        time_limit : int
            Time limit for Gurobi.
        """
        self.time_limit = time_limit
