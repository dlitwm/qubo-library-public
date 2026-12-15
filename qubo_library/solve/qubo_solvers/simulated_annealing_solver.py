import time

import neal

from qubo_library.enums.solvernames import SolverName
from qubo_library.model.qubo_models.qubo_model import QUBOModel
from qubo_library.solve.solver import Solver


class SimulatedAnnealingSolver(Solver):
    """
    Solves a QuboModel with Simulated Annealing.
    """

    def __init__(self, **kwargs):

        super().__init__(
            solver_name=SolverName.SIMULATEDANNEALINGSOLVER,
            solver_type="QUBO",
            title=kwargs.get("title", None),
        )

        self._num_reads = kwargs.get("num_reads", 100)
        self._num_sweeps = kwargs.get("num_sweeps", 500)
        self._sampler = neal.SimulatedAnnealingSampler()
        self._params = {"num_reads": self.num_reads, "num_sweeps": self.num_sweeps}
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

        if self.num_reads is None:
            self.num_reads = model.num_qubo_variables * 10
        if self.num_sweeps is None:
            self.num_sweeps = model.num_qubo_variables * 50

        self._last_run_solver_settings = {
            "num_reads": self.num_reads,
            "num_sweeps": self.num_sweeps,
        }

        print(
            "\n----------------------------------------------------------------------------- "
        )
        print(
            f"Running Simulated Annealing | {model.problem_name} | {model.num_qubo_variables} Variables  \n \
              Solver Settings: {self.num_reads} num reads | {self.num_sweeps} num sweeps."
        )
        print(
            "----------------------------------------------------------------------------- \n"
        )

        tic = time.perf_counter()
        response = self._sampler.sample(
            bqm=model.bqm, num_reads=self.num_reads, num_sweeps=self.num_sweeps
        )
        self._last_run_runtime = time.perf_counter() - tic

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
    def num_reads(self):
        """
        Getter for num_reads parameter.

        Returns
        -------
        int
            _description_
        """
        return self._num_reads

    @num_reads.setter
    def num_reads(self, num_reads: int):
        self._num_reads = num_reads

    def set_num_reads(self, num_reads: int):
        """
        Setter for num_reads parameter.

        Parameters
        ----------
        num_reads : _type_
            _description_
        """
        self.num_reads = num_reads

    @property
    def num_sweeps(self):
        """
        Getter for num_sweeos parameter.

        Returns
        -------
        int
            _description_
        """
        return self._num_sweeps

    @num_sweeps.setter
    def num_sweeps(self, num_sweeps: int):
        self._num_sweeps = num_sweeps

    def set_num_sweeps(self, num_sweeps: int):
        """
        Setter for num_sweeps parameter.

        Parameters
        ----------
        num_sweeps : int
            _description_
        """
        self.num_sweeps = num_sweeps
