import math
import os
import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB
from scipy.sparse.linalg import eigsh

from qubo_library.enums.solvernames import SolverName
from qubo_library.model.qubo_models.qubo_model import QUBOModel
from qubo_library.solve.solver import Solver


def _finite_float(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class GurobiQUBOSolver(Solver):
    """
    Solves a QuboModel with Gurobi in a quadratic fashion.
    """

    def __init__(self, **kwargs):

        super().__init__(
            solver_name=SolverName.GUROBIQUBOSOLVER,
            solver_type="QUBO",
            title=kwargs.get("title", None),
        )

        self._time_limit = kwargs.get("time_limit", 0)
        self._convex = kwargs.get("convex", False)
        self._params = {"time_limit": self._time_limit, "convex": self._convex}
        self.set_params(self._params)

    def solve(self, model: QUBOModel):
        """
        Solve method of solver.

        Parameters
        ----------
        model : QuboModel
            The model to be solved.

        Returns
        -------
        dict
            The solution to the problem in the form {varname: value} where varname is the value of the variable
            and value in {0, 1} is its value.
        """

        self._last_run_problem_instance_id = model.problem_instance_id
        self._last_run_model_instance_id = model.model_instance_id
        self._last_run_model = model
        self._last_run_problem_name = model.problem_name
        self._last_run_solver_settings = {"time_limit": self._time_limit}
        self._last_run_information = {}

        print(
            "\n----------------------------------------------------------------------------- "
        )
        print(
            f"Running Gurobi QUBO | {model.problem_name} | {model.num_qubo_variables} Variables  \n \
              Solver Settings: {self.time_limit} time limit"
        )
        print(
            "----------------------------------------------------------------------------- \n"
        )

        mip_model = gp.Model()
        x = mip_model.addMVar(shape=model.num_qubo_variables, vtype=GRB.BINARY)
        bqm, variables = model.bqm.relabel_variables_as_integers(inplace=False)
        lin, (I, J, vals), _ = bqm.to_numpy_vectors(sort_indices=True)
        Q = np.zeros(shape=(len(variables), len(variables)))
        for i in range(len(I)):
            Q[I[i], J[i]] = vals[i]
        for i in range(len(variables)):
            Q[i, i] = lin[i]

        # make Q symmetric
        Q = (Q + Q.T) / 2
        if self._convex:
            print("Creating Convex QUBO")
            smallest_eigenvalue, _ = eigsh(Q, k=1, which="SA")
            # Calculate the constant to add to the diagonal
            constant_to_add = (
                -smallest_eigenvalue[0] + 1 if smallest_eigenvalue[0] <= 0 else 0
            )
            Qconv = Q + np.eye(Q.shape[0]) * constant_to_add
            print("Smallest Eigenvalue:", smallest_eigenvalue[0])
            print("Constant to add for positive definiteness:", constant_to_add)
            mip_model.setObjective(
                x @ Qconv @ x
                - sum(x[i] * constant_to_add for i in range(len(variables)))
                + model.qubo_constant
            )
        else:
            mip_model.setObjective(x @ Q @ x + model.qubo_constant)
            mip_model.setParam("NonConvex", 2)
        os.makedirs("qubo_library/solve/mip/temp", exist_ok=True)
        mip_model.setParam(
            "LogFile",
            f"qubo_library/solve/mip/temp/PID_{model.problem_instance_id}-MID_{model.model_instance_id}_GurobiLog",
        )
        if self._time_limit > 0:
            mip_model.setParam("TimeLimit", self._time_limit)
        tic = time.perf_counter()
        mip_model.optimize()
        self._last_run_runtime = time.perf_counter() - tic
        solution_count = int(mip_model.SolCount)
        self._last_run_information.update(
            {
                "gurobi_status_code": int(mip_model.Status),
                "gurobi_solution_count": solution_count,
                "gurobi_incumbent_objective": (
                    _finite_float(mip_model.ObjVal) if solution_count else None
                ),
                "gurobi_best_bound": _finite_float(
                    getattr(mip_model, "ObjBound", None)
                ),
                "gurobi_mip_gap": (
                    _finite_float(getattr(mip_model, "MIPGap", None))
                    if solution_count
                    else None
                ),
            }
        )

        self._last_run_solution = {
            variables[int(var.VarName.split("C")[1])]: var.X
            for var in mip_model.getVars()
        }
        self._last_run_value, self._last_run_penalty_values = model.evaluate(
            self._last_run_solution
        )
        self._last_run_problem_value = model.get_problem_value(self._last_run_solution)
        self._last_run_information.update(
            {
                "problem_value": self._last_run_problem_value,
                "penalty_values": self._last_run_penalty_values,
            }
        )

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
