import numpy as np
import pyomo.environ as pyo

from qubo_library.enums.modelnames import MIPModelName
from qubo_library.interface.util import coo_str_to_dense
from qubo_library.model.general_qubo_problem import GeneralQUBOProblem
from qubo_library.model.mip_models.mip_model import MIPModel


class GeneralQUBOMIPModel(MIPModel, GeneralQUBOProblem):
    """
    Class for a general QUBO MIP model. A general QUBO reads min x^T Q x where Q is a square matrix and x a binary vector.
    """

    def __init__(
        self,
        qubo_matrix: str | np.ndarray,
        problem_instance_id: str = None,
        model_instance_id: str = None,
    ):
        """
        __init__ for the GeneralQUBOMIPModel class.

        Parameters
        ----------
        qubo_matrix : str
            The qubo matrix Q in coo-formatted string.
        problem_instance_id : str, optional
            ID (hash) of the Problem, by default None
        model_instance_id : str, optional
            ID (hash) of the MipModel, by default None
        """

        # Basic Data
        self._model_instance_id = model_instance_id
        self._mip_model_name = MIPModelName.GENERALQUBOMIP
        self._model_name = MIPModelName.GENERALQUBOMIP
        super().__init__(
            qubo_matrix=qubo_matrix, problem_instance_id=problem_instance_id
        )

        # QUBO
        if type(qubo_matrix) is str:
            self._Q = coo_str_to_dense(self._qubo_matrix)
        else:
            self._Q = qubo_matrix
        assert self._Q.shape[0] == self._Q.shape[1]
        self._num_qubo_variables = self._Q.shape[0]
        self._num_penalties = 0

        # Variables
        self._x = None
        self._num_variables = 0

        # MIP
        self._mip = pyo.ConcreteModel()

        # Building
        self._init_variable_space()
        self._create_mip()

    def _init_variable_space(self) -> None:
        """
        Set the variables for the MIP. Variable x[i] indicated whether node i is in set 0 or set 1. Variable y[i, j] is
        1 is edge (i, j) is in the cut, i. e. if x[i] != x[j].
        """
        self._mip.qubo_variables = pyo.Set(initialize=range(self._num_qubo_variables))
        self._mip.x = pyo.Var(self._mip.qubo_variables, domain=pyo.Binary)
        self._num_variables = self._num_qubo_variables

    def _create_mip(self) -> None:
        """
        Add constraints and objective function to model.
        """

        print(f"Create {self.mip_model_name.value} model and setting constraints...")

        self._set_objective()

    def _set_objective(self) -> None:
        """
        The objective function, which is the sum of the weights between nodes in set 0 and nodes in set 1.
        """

        def rule(model):
            return sum(
                self._Q[i, j] * model.x[i] * model.x[j]
                for i in range(self._num_qubo_variables)
                for j in range(self._num_qubo_variables)
            )

        self._mip.objective = pyo.Objective(rule=rule, sense=pyo.minimize)

    def interpret(self, solution: dict | None) -> dict:
        """
        Interpret a solution in terms of the General QUBO Problem. The solution is an assignment of the variables to the values 0 and 1.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        dict
            Readable information about the solution.
        """
        explanation = "The solution is an assignment 'variable_values' of the variables to the values 0 and 1."
        explanation += "\n The 'objective_value' is the value of x^T Q x."

        if solution is not None:
            status = "Solution is FEASIBLE"

            interpretation = {"variable_values": {}, "objective_value": 0}
            for i in range(self._num_variables):
                interpretation["variable_values"][self._mip.x[i].name] = solution[
                    self._mip.x[i].name
                ]
            interpretation["objective_value"] = sum(
                self._Q[i, j]
                * solution[self._mip.x[i].name]
                * solution[self._mip.x[j].name]
                for i in range(self._num_qubo_variables)
                for j in range(self._num_qubo_variables)
            )
        else:
            status = "Solution is INFEASIBLE"
            interpretation = {}
        infeasiblity_information = ""
        return status, explanation, interpretation, infeasiblity_information
