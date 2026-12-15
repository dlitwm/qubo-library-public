import warnings
from typing import Sequence

import numpy as np
from pyqubo import Binary, UserDefinedExpress

from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.model.maximum_cut_problem import MaximumCutProblem
from qubo_library.model.qubo_models.qubo_model import QUBOModel


class MaximumCutQUBOModel(QUBOModel, MaximumCutProblem):
    """
    Class for the maximum cut QUBO model. A maximum cut (MaxCut) problem is stated as follows. Given a weighted,
    graph G =(V, E), partition the set of nodes V into two sets U and U' such that the sum of the weights
    of edges with one endpoint in U and the other endpoint in U' is maximal.
    """

    def __init__(
        self,
        weighted_adjacency_matrix: np.ndarray,
        penalty_factors: Sequence[int] | None = None,
        problem_instance_id: str = None,
        model_instance_id: str = None,
    ):
        """
        __init__ for the MaximumCutQUBOModel class.

        Parameters
        ----------
        weighted_adjacency_matrix : np.array
            Adjacency matrix for Graph G where entry (i, j) is the weight of edge (i, j).
        penalty_factors : Sequence[int], optional
            Penalty factors for the QUBO model to balance the penalty terms.
        problem_instance_id : str, optional
            ID (hash) of the Problem, by default None
        model_instance_id : str, optional
            ID (hash) of the QuboModel, by default None
        """

        # Basic Data
        self._qubo_model_name = QUBOModelName.MAXIMUMCUTQUBO
        self._model_name = QUBOModelName.MAXIMUMCUTQUBO
        self._model_instance_id = model_instance_id
        if penalty_factors is None:
            self._penalty_factors = []
        else:
            self._penalty_factors = penalty_factors
        super().__init__(
            weighted_adjacency_matrix=weighted_adjacency_matrix,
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
        Set the variables for the QUBO. MaxCut variable x[i] = b iff node i is in partition set b for b in {0, 1}.
        """

        for i in range(self._num_nodes):
            self._x[i] = Binary(f"x_{i}")
            self._num_variables += 1

    def _create_qubo_expression(self) -> None:
        """
        Creates the BinaryQuadraticModel that describes the Maximum Cut Problem. It is the weighted sum of
        the penalty terms, added to the objective function to minimize. The penalty functions and objective function
        are created below.
        """

        print(f"Create {self.qubo_model_name.value} model and setting penalties...")

        default_term = sum(0 * self._x[var] for var in self._x)
        self._penalties = []
        self._objective = (default_term + self._get_objective()).compile().to_bqm()
        self._bqm = (
            sum(
                self._penalty_factors[i] * self._penalties[i]
                for i in range(len(self._penalties))
            )
            + self._objective
        )

    def _get_objective(self) -> UserDefinedExpress:
        """
        The objective function, which is the sum of the weights between nodes in set 0 and nodes in set 1. As we are
        minimizing, the objective function is negated.

        Returns
        -------
        UserDefinedExpress
            The PyQubo Expression object of the term.
        """

        return -sum(
            self._undirected_edge_weight(i, j)
            * (self._x[i] * (1 - self._x[j]) + self._x[j] * (1 - self._x[i]))
            for i, j in self._iter_undirected_edges()
        )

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
        Interpret a solution in terms of the Maximum Cut Problem. The solution is a partition of the nodes into two sets
        U and U', where the nodes in U are those with value 1 in the solution.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        dict
            The partition of the nodes into two sets U and U'.
        """
        explanation = "The solution is a partition of the nodes into two sets set_0 and set_1, where the nodes in set_0 are those with value 1 in the solution and the nodes in set_1 are those with value 0."
        explanation += "\n The cut_edges are the undirected edges between the two sets in the form ((u, v), w), where w is the edge weight. The cut_value is the sum of these edge weights."

        _, penalty_values = self.evaluate(solution)
        if sum(penalty_values) > 0:
            status = "Solution is INFEASIBLE. No interpretation available."
        else:
            status = "Solution is FEASIBLE"

        if sum(penalty_values) == 0:
            interpretation = {"set_0": [], "set_1": [], "cut_edges": [], "cut_value": 0}
            for i in range(self._num_nodes):

                if solution[str(self._x[i]).split("'")[1]] == 1:
                    interpretation["set_0"].append(i)
                else:
                    interpretation["set_1"].append(i)
            for i, j in self._iter_undirected_edges():
                if (
                    solution[str(self._x[i]).split("'")[1]]
                    != solution[str(self._x[j]).split("'")[1]]
                ):
                    interpretation["cut_edges"].append(
                        ((i, j), self._undirected_edge_weight(i, j))
                    )
                    interpretation["cut_value"] += self._undirected_edge_weight(i, j)
        else:
            interpretation = {}
        infeasibility_information = {}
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
