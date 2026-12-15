import warnings
from collections.abc import Sequence

import dimod
import numpy as np
from dimod.serialization.coo import loads
from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.model.general_qubo_problem import GeneralQUBOProblem
from qubo_library.model.qubo_models.qubo_model import QUBOModel
from scipy.sparse import coo_matrix


class GeneralQUBOQUBOModel(QUBOModel, GeneralQUBOProblem):
    """
    Class for a general QUBO. A general QUBO reads min x^T Q x where Q is a square matrix and x a binary vector.
    """

    def __init__(
        self,
        qubo_matrix: str | np.ndarray,
        penalty_factors: Sequence[int] | None = None,
        problem_instance_id: str = None,
        model_instance_id: str = None,
    ):
        """
        __init__ for the GeneralQUBOModel class.

        Parameters
        ----------
        qubo_matrix : str
            The qubo matrix Q in coo-formatted string.
        penalty_factors : Sequence[int], optional
            Penalty factors for the QUBO model to balance the penalty terms, empty in this case.
        problem_instance_id : str, optional
            ID (hash) of the Problem, by default None
        model_instance_id : str, optional
            ID (hash) of the QuboModel, by default None
        """

        # Basic Data
        self._model_instance_id = model_instance_id
        self._qubo_model_name = QUBOModelName.GENERALQUBO
        self._model_name = QUBOModelName.GENERALQUBO

        if penalty_factors is None:
            self._penalty_factors = []
        else:
            self._penalty_factors = penalty_factors
        super().__init__(
            qubo_matrix=qubo_matrix, problem_instance_id=problem_instance_id
        )

        # QUBO
        if type(qubo_matrix) is str:
            self._bqm = loads(qubo_matrix, vartype=dimod.Vartype.BINARY)
        elif type(qubo_matrix) is np.ndarray:
            qubo_matrix_coo = coo_matrix(qubo_matrix)
            qubo_matrix_coo_string = ""
            for i, j, val in zip(
                qubo_matrix_coo.row.tolist(),
                qubo_matrix_coo.col.tolist(),
                qubo_matrix_coo.data.tolist(),
            ):
                qubo_matrix_coo_string += f"{i} {j} {val}\n"
            self._bqm = loads(qubo_matrix_coo_string, vartype=dimod.Vartype.BINARY)
        self._objective = self._bqm
        self._bqm.relabel_variables(
            {i: f"x_{i}" for i in range(self._bqm.num_variables)}, inplace=True
        )
        self._penalties = []
        self._qubo_constant = self._bqm.offset
        self._num_penalties = 0
        self._num_variables = self._bqm.num_variables

    def interpret(self, solution: dict) -> dict:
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

        _, penalty_values = self.evaluate(solution)
        if sum(penalty_values) > 0:
            status = "Solution is INFEASIBLE. No interpretation available."
        else:
            status = "Solution is FEASIBLE"

        if sum(penalty_values) == 0:
            interpretation = {"variable_values": {}, "objective_value": 0}
            for var in self._bqm.variables:
                interpretation["variable_values"][str(var)] = solution[str(var)]
            interpretation["objective_value"] = self.get_problem_value(solution)
        else:
            interpretation = {}
        infeasibility_information = {}
        return status, explanation, interpretation, infeasibility_information

    def get_problem_value(self, solution: dict) -> float:
        """
        Return the evaluation on the corresponding MIP model. In this case, its the objective value itself.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        float
            The objective value as returned by the MIP for comparison.
        """

        val, penalties = self.evaluate(solution)
        if sum(penalties) > 0:
            warnings.warn(
                "Warning: Solution is infeasible. No corresponding MIP value existing."
            )

        return val
