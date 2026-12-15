import numpy as np
from dimod import CQM, Binary
from yaml import warnings

from qubo_library.enums.modelnames import CQMModelName
from qubo_library.model.cqm_models.cqm_model import CQMModel
from qubo_library.model.maximum_cut_problem import MaximumCutProblem


class MaximumCutCQMModel(CQMModel, MaximumCutProblem):
    """
    Class for maximum cut CQM model. A maximum cut problem is stated as follows. Given a
    Graph G = (V, E), partition the nodes V into two sets such that the number of edges between the sets is maximized.
    """

    def __init__(
        self,
        weighted_adjacency_matrix: np.ndarray,
        problem_instance_id: str | None = None,
        model_instance_id: str | None = None,
    ):
        """
        __init__ for the MaximumCutCQMModel class.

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
        self._cqm_model_name = CQMModelName.MAXIMUMCUTCQM
        self._model_name = CQMModelName.MAXIMUMCUTCQM

        super().__init__(
            weighted_adjacency_matrix=weighted_adjacency_matrix,
            problem_instance_id=problem_instance_id,
        )

        # Variables
        self._x = dict()
        self._y = dict()
        self._num_variables = 0
        self._init_variable_space()

        # CQM Model
        self._cqm = CQM()

        # Constraints and Objective
        self._create_cqm()

    def _init_variable_space(self) -> None:
        """
        Set the variables for the CQM. Variable x[i] indicates whether node i is in set 0 or set 1. Variable y[i, j] is
        1 is edge (i, j) is in the cut, i. e. if x[i] != x[j].
        """

        for i in range(self._num_nodes):
            self._x[i] = Binary(f"x_{i}")
            self._num_variables += 1

        for i in range(self._num_nodes - 1):
            for j in range(i + 1, self._num_nodes):
                self._y[i, j] = Binary(f"y_{i}_{j}")
                self._num_variables += 1

    def _create_cqm(self) -> None:

        print(f"Create {self.cqm_model_name.value} model and setting constraints...")

        self._add_constraints_bound_y_above()
        self._add_constraints_bound_y_diff_above()
        self._add_constraints_bound_y_diff_below_abs_positive()
        self._add_constraints_bound_y_diff_below_abs_negative()
        self._set_objective()

    def _add_constraints_bound_y_above(self) -> None:
        """
        Ensure that y[i, j] = 0 if x[i] = x[j] = 0 for all edges (i, j)
        """
        for i in range(self._num_nodes):
            for j in range(i + 1, self._num_nodes):
                self._cqm.add_constraint(
                    self._y[i, j] - self._x[i] - self._x[j] <= 0,
                    label=f"bound_y_above_{i}_{j}",
                )

    def _add_constraints_bound_y_diff_above(self) -> None:
        """
        Ensure that y[i, j] = 0 if x[i] = x[j] = 1 for all edges (i, j)
        """
        for i in range(self._num_nodes):
            for j in range(i + 1, self._num_nodes):
                self._cqm.add_constraint(
                    self._y[i, j] + self._x[i] + self._x[j] <= 2,
                    label=f"bound_y_diff_above_{i}_{j}",
                )

    def _add_constraints_bound_y_diff_below_abs_negative(self) -> None:
        """
        Ensure that y[i, j] = 1 if x[i] = 1 and x[j] = 0 for all edges (i, j)
        """
        for i in range(self._num_nodes):
            for j in range(i + 1, self._num_nodes):
                self._cqm.add_constraint(
                    self._y[i, j] - self._x[i] + self._x[j] >= 0,
                    label=f"bound_y_diff_below_abs_negative_{i}_{j}",
                )

    def _add_constraints_bound_y_diff_below_abs_positive(self) -> None:
        """
        Ensure that y[i, j] = 1 if x[i] = 0 and x[j] = 1 for all edges (i, j)
        """
        for i in range(self._num_nodes):
            for j in range(i + 1, self._num_nodes):
                self._cqm.add_constraint(
                    self._y[i, j] - self._x[j] + self._x[i] >= 0,
                    label=f"bound_y_diff_below_abs_positive_{i}_{j}",
                )

    def _set_objective(self) -> None:
        """
        The objective function, which is the sum of the weights between nodes in set 0 and nodes in set 1.
        """

        self._cqm.set_objective(
            -sum(
                self._undirected_edge_weight(i, j) * self._y[i, j]
                for i, j in self._iter_undirected_edges()
            )
        )

    def evaluate(self, solution: dict) -> float:
        """
        Evaluate a solution on the objective.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        float
            The value of the solution on the objective.
        """
        return self.cqm.objective.energy(solution)

    def interpret(self, solution: dict | None) -> dict:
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

        if solution is not None:
            status = "Solution is FEASIBLE"

            interpretation = {"set_0": [], "set_1": [], "cut_edges": [], "cut_value": 0}

            for i in range(self._num_nodes):

                if solution[self._x[i].name] == 1:
                    interpretation["set_0"].append(i)
                else:
                    interpretation["set_1"].append(i)
            for i, j in self._iter_undirected_edges():
                if solution[self._y[i, j].name] == 1:
                    interpretation["cut_edges"].append(
                        ((i, j), self._undirected_edge_weight(i, j))
                    )
                    interpretation["cut_value"] += self._undirected_edge_weight(i, j)
        else:
            status = "Solution is INFEASIBLE"
            interpretation = {}
        infeasiblity_information = ""
        return status, explanation, interpretation, infeasiblity_information

    def get_problem_value(self, solution: dict) -> float:
        """
        Return the evaluation on the corresponding CQM model. In this case, its the negation of
        the objective value.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        float
            The objective value as returned by the CQM for comparison.
        """

        if solution is not None:
            val = -self.cqm.objective.energy(solution)
        else:
            val = None
            warnings.warn(
                "Warning: Solution is infeasible. No corresponding CQM value existing."
            )

        return val
