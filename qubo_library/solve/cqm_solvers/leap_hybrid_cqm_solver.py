import time

from dwave.system import LeapHybridCQMSampler

from qubo_library.enums.solvernames import SolverName
from qubo_library.model.cqm_models.cqm_model import CQMModel
from qubo_library.solve.solver import Solver


class LeapHybridCQMSolver(Solver):
    """
    Solves a CQMModel with DWaves LeapHybrid Constrained Quadratic Model Solver.
    """

    def __init__(self, **kwargs):

        super().__init__(
            solver_name=SolverName.LEAPHYBRIDCQMSOLVER,
            solver_type="CQM",
            title=kwargs.get("title", None),
        )

        self._time_limit = kwargs.get("time_limit", None)
        with open("qubo_library\\data\\admin\\dwave_token", "r") as file:
            token = file.read()
        self._sampler = LeapHybridCQMSampler(token=token)
        self._params = {"time_limit": self.time_limit}
        self.set_params(self._params)

    def solve(self, model: CQMModel):
        """
        Solve method of solver.

        Parameters
        ----------
        model : CQMModel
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
        if self._time_limit is None:
            self._time_limit = min(120, model.num_cqm_variables * 2)
        self._last_run_solver_settings = {"time_limit": self.time_limit}

        print(
            "\n----------------------------------------------------------------------------- "
        )
        print(
            f"Running Leap Hybrid CQM Solver | {model.problem_name} | {model.num_cqm_variables} Variables \n \
                with time limit {self._time_limit}"
        )
        print(
            "----------------------------------------------------------------------------- \n"
        )

        tic = time.perf_counter()
        response = self._sampler.sample_cqm(model.cqm, time_limit=self._time_limit)
        self._last_run_runtime = time.perf_counter() - tic
        self._last_run_information.update({"timing": response.info})
        # Check if all solutions are infeasible
        if not any(response.data_vectors["is_feasible"]):
            self._last_run_solution = None
        else:
            best_record = min(
                (rec for rec in response._record if rec[4]), key=lambda r: r[1]
            )
            self._last_run_solution = {
                response.variables[i]: best_record[0][i]
                for i in range(len(response.variables))
            }
        self._last_run_value = model.evaluate(self._last_run_solution)
        self._last_run_problem_value = model.get_problem_value(self._last_run_solution)

        return self._last_run_solution

    @property
    def time_limit(self):
        """
        Getter for time_limit parameter.

        Returns
        -------
        int
            Time Limit for LeapHybridSampler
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
            Time Limit for LeapHybridSampler
        """
        self.time_limit = time_limit
