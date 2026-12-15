import time

from dwave.system import LeapHybridBQMSampler

from qubo_library.enums.solvernames import SolverName
from qubo_library.model.qubo_models.qubo_model import QUBOModel
from qubo_library.solve.solver import Solver


class LeapHybridBQMSolver(Solver):
    """
    Solves a QuboModel with DWaves LeapHybrid Binary Quadratic Model Solver.
    """

    def __init__(self, **kwargs):

        super().__init__(
            solver_name=SolverName.LEAPHYBRIDBQMSOLVER,
            solver_type="QUBO",
            title=kwargs.get("title", None),
        )

        self._time_limit = kwargs.get("time_limit", None)
        with open("qubo_library\\data\\admin\\dwave_token", "r") as file:
            token = file.read()
        self._sampler = LeapHybridBQMSampler(token=token)
        self._params = {"time_limit": self.time_limit}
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
        if self.time_limit is None:
            self._time_limit = min(120, model.num_qubo_variables * 2)

        self._last_run_solver_settings = {"time_limit": self._time_limit}

        print(
            "\n----------------------------------------------------------------------------- "
        )
        print(
            f"Running Leap Hybrid | {model.problem_name} | {model.num_qubo_variables} Variables \n \
                with time limit {self._time_limit}"
        )
        print(
            "----------------------------------------------------------------------------- \n"
        )

        tic = time.perf_counter()
        if self._time_limit < 0:
            response = self._sampler.sample(bqm=model.bqm)
        else:
            response = self._sampler.sample(bqm=model.bqm, time_limit=self._time_limit)
        self._last_run_runtime = time.perf_counter() - tic
        self._last_run_information.update({"timing": response.info})
        self._last_run_solution = {
            var: int(response.first.sample[var]) for var in response.first.sample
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
