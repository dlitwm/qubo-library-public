import time

from dwave.system import DWaveSampler, EmbeddingComposite

from qubo_library.enums.solvernames import SolverName
from qubo_library.model.qubo_models.qubo_model import QUBOModel
from qubo_library.solve.solver import Solver


class DWaveQuantumPrototype23(Solver):
    """
    Solves a QuboModel with DWaves Quantum Device, Prototype 2.3 with Zephyr Architecture.
    """

    def __init__(self, **kwargs):

        super().__init__(
            solver_name=SolverName.DWAVEQUANTUMPROTOTYPE23,
            solver_type="QUBO",
            title=kwargs.get("title", None),
        )

        self._num_reads = kwargs.get("num_reads", 100)
        with open("qubo_library\\data\\admin\\dwave_token", "r") as file:
            token = file.read()
        self._sampler_name = kwargs.get("sampler_name", "Advantage2_prototype2.3")
        self._sampler = DWaveSampler(token=token, solver=self._sampler_name)
        self._embedding = EmbeddingComposite(self._sampler)
        self._params = {"num_reads": self.num_reads, "sampler": self._sampler_name}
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
        self._last_run_solver_settings = {"num_reads": self.num_reads}

        print(
            "\n----------------------------------------------------------------------------- "
        )
        print(
            f"Running DWave Quantum Prototype 2.2 | {model.problem_name} | {model.num_qubo_variables} Variables  \n \
              Solver Settings: {self.num_reads} num reads"
        )
        print(
            "----------------------------------------------------------------------------- \n"
        )

        tic = time.perf_counter()
        try:
            response = self._embedding.sample(bqm=model.bqm, num_reads=self.num_reads)
            self._last_run_runtime = time.perf_counter() - tic
            self._last_run_information.update({"timing": response.info["timing"]})
            self._last_run_solution = {
                var: int(response.first.sample[var]) for var in response.first.sample
            }
            self._last_run_value, self._last_run_penalty_values = model.evaluate(
                self._last_run_solution
            )
            self._last_run_problem_value = model.get_problem_value(
                self._last_run_solution
            )
            self._last_run_information.update(
                {
                    "problem_value": self._last_run_problem_value,
                    "penalty_values": self._last_run_penalty_values,
                }
            )
        except ValueError:
            print("No Embedding Found")
            self._last_run_runtime = time.perf_counter() - tic
            self._last_run_information.update(
                {"timing": "-0.0", "exception": "no_embedding"}
            )
            self._last_run_solution = None
            self._last_run_value, self._last_run_penalty_values = 0.0, 100 * sum(
                model.penalty_factors
            )
            self._last_run_problem_value = 0.0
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
        num_reads : int
            _description_
        """
        self.num_reads = num_reads
