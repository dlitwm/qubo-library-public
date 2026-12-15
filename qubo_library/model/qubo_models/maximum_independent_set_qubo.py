import warnings
from collections.abc import Sequence
from itertools import product

import numpy as np
from pyqubo import Binary, UserDefinedExpress

from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.enums.parameters import MaximumIndependentSetParameter
from qubo_library.model.maximum_independent_set_problem import (
    MaximumIndependentSetProblem,
)
from qubo_library.model.qubo_models.qubo_model import QUBOModel


class MaximumIndependentSetQUBOModel(QUBOModel, MaximumIndependentSetProblem):
    """
    Class for maximum independent set QUBO model. An independent set problem is stated as follows. Given
    Graph G = (V, E), chose maximal subset U of nodes V in size such that no two nodes in U are connected by an edge in E.
    """

    def __init__(
        self,
        adjacency_matrix: np.ndarray,
        penalty_factors: Sequence[int] | None = None,
        node_weights: np.ndarray = None,
        problem_instance_id: str = None,
        model_instance_id: str = None,
    ):
        """
        __init__ for the MaximumIndependentSetQUBOModel class.

        Parameters
        ----------
        adjacency_matrix : np.array
            Adjacency matrix for graph G.
        penalty_factors : Sequence[int], optional
            Penalty factors for the QUBO model to balance the penalty terms.
        problem_instance_id : str, optional
            ID (hash) of the Problem, by default None
        model_instance_id : str, optional
            ID (hash) of the QuboModel, by default None
        """

        # Basic Data
        self._model_instance_id = model_instance_id
        self._qubo_model_name = QUBOModelName.MAXIMUMINDEPENDENTSETQUBO
        self._model_name = QUBOModelName.MAXIMUMINDEPENDENTSETQUBO

        if node_weights is None:
            node_weights = [1 for _ in range(len(adjacency_matrix))]
        if penalty_factors is None:
            max_edge_weight = max(
                (
                    node_weights[i] + node_weights[j]
                    for i in range(len(adjacency_matrix))
                    for j in range(len(adjacency_matrix))
                    if adjacency_matrix[i, j] > 0
                ),
                default=0,
            )
            self._penalty_factors = [(max_edge_weight + 1) / 2]
        else:
            self._penalty_factors = penalty_factors
        super().__init__(
            adjacency_matrix=adjacency_matrix,
            node_weights=node_weights,
            problem_instance_id=problem_instance_id,
        )

        # Variables
        self._x = dict()
        self._num_variables = 0
        self._init_variable_space()

        # QUBO
        self._create_qubo_expression()
        self._num_penalties = len(self._penalties)
        self._qubo_constant = self._bqm.offset

    def _init_variable_space(self) -> None:
        """
        Set the variables for the QUBO. MIS variable x[i] = 1 iff node i is contained in the independent set.
        """

        for i in range(self._num_nodes):
            self._x[i] = Binary(f"x_{i}")
            self._num_variables += 1

    def _create_qubo_expression(self) -> None:
        """
        Creates the BinaryQuadraticModel that describes the Maximum Independent Set Problem. It is the weighted sum of
        the penalty terms, added to the objective function to minimize. The penalty functions and objective function
        are created below.
        """

        print(f"Create {self.qubo_model_name.value} model and setting penalties...")

        default_term = sum(0 * self._x[var] for var in self._x)

        self._penalties = [
            (default_term + self._get_penalty_independence()).compile().to_bqm()
        ]
        self._objective = (default_term + self._get_objective()).compile().to_bqm()
        self._bqm = (
            sum(
                self._penalty_factors[i] * self._penalties[i]
                for i in range(len(self._penalties))
            )
            + self._objective
        )

    def _get_penalty_independence(self) -> UserDefinedExpress:
        """
        Ensures the independence constraint. If two nodes i, j that are connected are chosen, this function adds +1.

        Returns
        -------
        UserDefinedExpress
            The PyQubo Expression object of the term.
        """

        return sum(
            self._adjacency_matrix[i, j] * self._x[i] * self._x[j]
            for i, j in product(range(self._num_nodes), range(self._num_nodes))
        )

    def _get_objective(self) -> UserDefinedExpress:
        """
        The objective function, which is the number of nodes in the independent set, i. e. the number of binary
        variables set to 1.

        Returns
        -------
        UserDefinedExpress
            The PyQubo Expression object of the term.
        """

        return -sum(self._x[i] * self._node_weights[i] for i in range(self._num_nodes))

    def evaluate(self, solution: dict) -> float:
        """
        Evaluate a solution on the objective and penalties separately.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        float
            The value of the solution on the objective and the penalties separately.
        """
        return self._objective.energy(solution), [
            self._penalties[i].energy(solution) for i in range(len(self._penalties))
        ]

    def interpret(self, solution: dict) -> dict:
        """
        Interpret a solution in terms of the Maximum Independent Set Problem. The solution is subset of the nodes s.t. no two nodes are connected by some edge.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        dict
            Readable information about the solution.
        """
        explanation = "The solution is a subset 'set' of the nodes s.t. no two nodes are connected by some edge. Each entry is a pair (n, w), where n is the index of the node and w its weight"
        explanation += "\n The value is the number of nodes in 'set' in the unweighted case or the sum of the node weights in 'set' in the weighted case."

        _, penalty_values = self.evaluate(solution)
        if sum(penalty_values) > 0:
            status = "Solution is INFEASIBLE. No interpretation available."
        else:
            status = "Solution is FEASIBLE"

        if sum(penalty_values) == 0:
            interpretation = {"set": [], "value": 0}
            for i in range(self._num_nodes):
                if solution[str(self._x[i]).split("'")[1]] == 1:
                    interpretation["set"].append((i, self._node_weights[i]))
                    interpretation["value"] += self._node_weights[i]
        else:
            interpretation = {}
        infeasibility_information = {}
        infeasibility_information.update({"Penalty_0: Independence": penalty_values[0]})
        return status, explanation, interpretation, infeasibility_information

    def get_problem_value(self, solution: dict) -> float:
        """
        Return the evaluation on the corresponding MIP model. In this case, its the negation of
        the objective value.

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

        return -val
