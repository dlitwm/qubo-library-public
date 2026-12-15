import gurobipy as gp
import numpy as np

from qubo_library.enums.modelnames import MIPModelName
from qubo_library.model.maximum_independent_set_problem import (
    MaximumIndependentSetProblem,
)
from qubo_library.model.mip_models.mip_model import MIPModel


class MaximumIndependentSetMIPModel(MIPModel, MaximumIndependentSetProblem):
    """
    Class for (unweighted) maximum independent set MIP model. An independent set problem is stated as follows. Given a
    Graph G = (V, E), chose maximal subset U of nodes V in size such that no two nodes in U are connected by an edge
    in E.
    """

    def __init__(
        self,
        adjacency_matrix: np.array,
        problem_instance_id: str = None,
        model_instance_id: str = None,
    ):
        """
        __init__ for the MaximumIndependentSetMIPModel class.

        Parameters
        ----------
        adjacency_matrix : np.array
            Adjacency matrix for graph G.
        """

        # Basic Data
        super().__init__(adjacency_matrix, problem_instance_id)
        self._model_instance_id = model_instance_id
        self._mip_model_name = MIPModelName.MAXIMUMINDEPENDENTSETMIP

        # Variables
        self._x = None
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

    def _create_mip(self) -> None:
        """
        Add constraints and objective function to model.
        """

        print("Create mip model and setting constraints...")

        self._add_constraints_independency()
        self._set_objective()

    def _add_constraints_independency(self) -> None:
        """
        Assert that the independency constraint holds, i. e. that no two nodes that are connected via some edge are
        contained in the independent set.
        """
        edges = [
            (i, j)
            for i in range(self._num_nodes)
            for j in range(self._num_nodes)
            if self._adjacency_matrix[i, j] > 0
        ]
        self._mip.addConstrs(
            (self._x[edge[0]] + self._x[edge[1]] <= 1 for edge in edges), "Independency"
        )

    def _set_objective(self) -> None:
        """
        The objective function, which is the number of nodes in the independent set.
        """

        self._mip.setObjective(
            sum(self._x[i] for i in range(self._num_nodes)), gp.GRB.MAXIMIZE
        )
