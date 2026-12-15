import time

import numpy as np
from qiskit.primitives import BackendSampler, Estimator, Sampler
from qiskit_aer import AerSimulator
from qiskit_algorithms import QAOA
from qiskit_algorithms.optimizers import ADAM, COBYLA, L_BFGS_B, NELDER_MEAD, SPSA
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_optimization.converters import QuadraticProgramToQubo

from qubo_library.enums.solvernames import SolverName
from qubo_library.model.qubo_models.qubo_model import QUBOModel
from qubo_library.solve.solver import Solver


class QAOASolver(Solver):
    """
    Solves a QuboModel QISKIT Quantum Approximate Optimization Algorithm (QAOA) solver.
    """

    def __init__(self, **kwargs):

        super().__init__(
            solver_name=SolverName.QAOASOLVER,
            solver_type="QUBO",
            title=kwargs.get("title", None),
        )
        self._optimizer_name = kwargs.get("optimizer", "L_BFGS_B")
        self._noisy = kwargs.get("noisy", False)
        self._num_shots = kwargs.get("num_shots", None)
        self._num_reps = kwargs.get("num_reps", None)
        if kwargs.get("backend", None) is None:
            if self._noisy:
                self._backend = AerSimulator(
                    method="density_matrix", shots=self.num_shots
                )
            else:
                self._backend = AerSimulator(
                    method="statevector", noise_model=None
                )  # , shots= self.num_shots)
            self.aer_backend = True
        else:
            self._backend = kwargs.get("backend")
            self.aer_backend = False

        self._sampler = BackendSampler(backend=self._backend)
        if self._optimizer_name == "COBYLA":
            self.optimizer = COBYLA()
        elif self._optimizer_name == "L_BFGS_B":
            self.optimizer = L_BFGS_B()
        elif self._optimizer_name == "SPSA":
            self.optimizer = SPSA()
        elif self._optimizer_name == "NELDER_MEAD":
            self.optimizer = NELDER_MEAD()
        elif self._optimizer_name == "ADAM":
            self.optimizer = ADAM()
        else:
            raise ValueError(f"Invalid optimizer: {self._optimizer_name}")
        self.qaoa = QAOA(
            sampler=self._sampler,
            optimizer=self.optimizer,
            reps=self._num_reps if self._num_reps is not None else 1,
        )
        self.minimum_eigen_optimizer = MinimumEigenOptimizer(self.qaoa)
        self._params = {
            "optimizer": self._optimizer_name,
            "noisy": self._noisy,
            "num_shots": self._num_shots,
            "num_reps": self._num_reps,
        }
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
        self._last_run_solver_settings = {}

        """ 
        problem = QuadraticProgram()
        num_vars = model.num_qubo_variables
        for i in range(num_vars):
            problem.binary_var(name=f'x{i}')
        problem.minimize(quadratic=model.bqm.quadratic)

        qaoa = QAOA(sampler= self._simulator, optimizer=optimizer, reps=self._num_reps)
        minimum_eigen_optimizer = MinimumEigenOptimizer(qaoa)

        qp = QuadraticProgramToQubo().convert(model.bqm.to_qubo()[0])
        result = minimum_eigen_optimizer.solve(qp)
        response = result.samples()[0]
        """
        qp = QuadraticProgram()
        for var in model.bqm.variables:
            qp.binary_var(name=var)
        # Set linear terms
        linear_terms = {var: coef for var, coef in model.bqm.linear.items()}
        quadratic_terms = {
            var_pair: coef for var_pair, coef in model.bqm.quadratic.items()
        }
        qp.minimize(
            linear=linear_terms, quadratic=quadratic_terms, constant=model.bqm.offset
        )

        if self.num_shots is None:
            self.set_num_shots(model.num_qubo_variables * 10)
        if self.num_reps is None:
            self.set_num_reps(1)
        # Set quadratic terms
        print(
            "\n----------------------------------------------------------------------------- "
        )
        print(
            f"        Running QAOA | {model.problem_name} | {model.num_qubo_variables} Variables  \n \
Solver Settings: {self.num_shots} num shots | {self.num_reps} num reps | {self._optimizer_name} optimizer | noise: {self._noisy}  \n"
        )
        print(
            "----------------------------------------------------------------------------- \n"
        )

        tic = time.perf_counter()
        response = self.minimum_eigen_optimizer.solve(qp)

        # response = self._embedding.sample(bqm = model.bqm, num_reads=self.num_reads)
        self._last_run_runtime = time.perf_counter() - tic
        self._last_run_information.update({})
        self._last_run_solution = dict(
            zip([var.name for var in qp.variables], response.x)
        )
        self._last_run_value, self._last_run_penalty_values = model.evaluate(
            self._last_run_solution
        )
        self._last_run_value = response.fval
        self._last_run_problem_value = model.get_problem_value(self._last_run_solution)
        self._last_run_information.update(
            {
                "problem_value": self._last_run_problem_value,
                "penalty_values": self._last_run_penalty_values,
            }
        )

        return self._last_run_solution

    @property
    def num_shots(self):
        """
        Getter for num_shots parameter.

        Returns
        -------
        int
            _description_
        """
        return self._num_shots

    @num_shots.setter
    def num_shots(self, num_shots: int):
        self._num_shots = num_shots
        if self.aer_backend:
            self._backend.set_option("shots", self._num_shots)

    def set_num_shots(self, num_shots: int):
        """
        Setter for num_shots parameter.

        Parameters
        ----------
        num_shots : int
            _description_
        """
        self.num_shots = num_shots

    @property
    def num_reps(self):
        """
        Getter for num_reps parameter.

        Returns
        -------
        int
            _description_
        """
        return self._num_reps

    @num_reps.setter
    def num_reps(self, num_reps: int):
        self._num_reps = num_reps
        self.qaoa.reps = self._num_reps

    def set_num_reps(self, num_reps: int):
        """
        Setter for num_reps parameter.

        Parameters
        ----------
        num_reps : int
            _description_
        """
        self.num_reps = num_reps
