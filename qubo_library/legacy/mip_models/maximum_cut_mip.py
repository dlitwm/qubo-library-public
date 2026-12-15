import gurobipy as gp
import numpy as np

from qubo_library.enums.modelnames import MIPModelName
from qubo_library.model.maximum_cut_problem import MaximumCutProblem
from qubo_library.model.mip_models.mip_model import MIPModel


class MaximumCutMIPModel(MIPModel, MaximumCutProblem):
    """
    Class for the maximum cut MIP model. A maximum cut (MaxCut) problem is stated as follows. Given a weighted,
    graph G =(V, E), partition the set of nodes V into two sets U and U' such that the sum of the weights
    of edges with one endpoint in U and the other endpoint in U' is maximal.
    """

    def __init__(
        self,
        weighted_adjacency_matrix: np.array,
        problem_instance_id: str = None,
        model_instance_id: str = None,
    ):
        """
        __init__ for the MaximumCutMIPModel class.

        Parameters
        ----------
        weighted_adjacency_matrix : np.array
            Adjacency matrix for Graph G where entry (i, j) is the weight of edge (i, j).
        """

        # Basic Data
        self._mip_model_name = MIPModelName.MAXIMUMCUTMIP
        self._model_instance_id = model_instance_id
        super().__init__(weighted_adjacency_matrix, problem_instance_id)

        # Variables
        self._x = None
        self._y = None
        self._num_variables = 0

        # MIP
        self._mip = gp.Model()

        # Building
        self._init_variable_space()
        self._create_mip()

    def _init_variable_space(self) -> None:
        """
        Set the variables for the MIP. Variable x[i] indicated whether node i is in set 0 or set 1. Variable y[i, j] is
        1 is edge (i, j) is in the cut, i. e. if x[i] != x[j].
        """

        self._x = self._mip.addVars(self._num_nodes, vtype=gp.GRB.BINARY, name="x")
        self._num_variables += self._num_nodes
        self._y = self._mip.addVars(
            (
                (i, j)
                for i in range(self._num_nodes - 1)
                for j in range(i + 1, self._num_nodes)
            ),
            vtype=gp.GRB.INTEGER,
            name="y",
        )
        self._num_variables += len(
            [
                (i, j)
                for i in range(self._num_nodes - 1)
                for j in range(i + 1, self._num_nodes)
            ]
        )

    def _create_mip(self) -> None:
        """
        Add constraints and objective function to model.
        """

        print("Create mip model and setting constraints...")

        self._add_constraints_bound_y_above()
        self._add_constraints_bound_y_diff_above()
        self._add_constraints_bound_y_diff_below_abs_positive()
        self._add_constraints_bound_y_diff_below_abs_negative()
        self._set_objective()

    def _add_constraints_bound_y_above(self) -> None:
        """
        _summary_
        """
        self._mip.addConstrs(
            self._y[i, j] <= self._x[i] + self._x[j]
            for i in range(self._num_nodes - 1)
            for j in range(i + 1, self._num_nodes)
        )

    def _add_constraints_bound_y_diff_above(self) -> None:
        """
        _summary_
        """
        self._mip.addConstrs(
            self._y[i, j] <= 2 - self._x[i] - self._x[j]
            for i in range(self._num_nodes - 1)
            for j in range(i + 1, self._num_nodes)
        )

    def _add_constraints_bound_y_diff_below_abs_negative(self) -> None:
        """
        _summary_
        """

        self._mip.addConstrs(
            self._y[i, j] >= self._x[i] - self._x[j]
            for i in range(self._num_nodes - 1)
            for j in range(i + 1, self._num_nodes)
        )

    def _add_constraints_bound_y_diff_below_abs_positive(self) -> None:
        """
        _summary_
        """

        self._mip.addConstrs(
            self._y[i, j] >= self._x[j] - self._x[i]
            for i in range(self._num_nodes - 1)
            for j in range(i + 1, self._num_nodes)
        )

    def _set_objective(self) -> None:
        """
        The objective function, which is the sum of the weights between nodes in set 0 and nodes in set 1.
        """

        self._mip.setObjective(
            sum(
                self._undirected_edge_weight(i, j) * self._y[i, j]
                for i in range(self._num_nodes - 1)
                for j in range(i + 1, self._num_nodes)
            ),
            gp.GRB.MAXIMIZE,
        )
