import numpy as np
import pyomo.environ as pyo

from qubo_library.enums.modelnames import MIPModelName
from qubo_library.model.maximum_independent_set_problem import (
    MaximumIndependentSetProblem,
)
from qubo_library.model.mip_models.mip_model import MIPModel


class MaximumIndependentSetMIPModel(MIPModel, MaximumIndependentSetProblem):
    """
    Class for maximum independent set Pyomo model. An independent set problem is stated as follows. Given a
    Graph G = (V, E), chose maximal subset U of nodes V in size such that no two nodes in U are connected by an edge
    in E.
    """

    def __init__(
        self,
        adjacency_matrix: np.ndarray,
        node_weights: np.ndarray | None = None,
        problem_instance_id: str | None = None,
        model_instance_id: str | None = None,
    ):
        """
        __init__ for the MaximumIndependentSetPyomoModel class.

        Parameters
        ----------
        adjacency_matrix : np.array
            Adjacency matrix for graph G.
        problem_instance_id : str, optional
            ID (hash) of the Problem, by default None
        model_instance_id : str, optional
            ID (hash) of the MipModel, by default None
        """
        # Basic Data
        self._model_instance_id = model_instance_id
        self._mip_model_name = MIPModelName.MAXIMUMINDEPENDENTSETMIP
        self._model_name = MIPModelName.MAXIMUMINDEPENDENTSETMIP

        if node_weights is None:
            node_weights = [1 for _ in range(len(adjacency_matrix))]
        super().__init__(
            adjacency_matrix=adjacency_matrix,
            node_weights=node_weights,
            problem_instance_id=problem_instance_id,
        )

        # Variables
        self._num_variables = 0

        # Pyomo Model
        self._mip = pyo.ConcreteModel()

        # Building
        self._init_variable_space()
        self._create_mip()

    def _init_variable_space(self) -> None:
        """
        Set the variables for the MIP. Variable x[i] indicated whether node i is in set 0 or set 1. Variable y[i, j] is
        1 is edge (i, j) is in the cut, i. e. if x[i] != x[j].
        """
        self._mip.nodes = pyo.Set(initialize=range(self._num_nodes))
        self._mip.edges = pyo.Set(
            initialize=[
                (i, j)
                for i in range(self._num_nodes)
                for j in range(self._num_nodes)
                if self._adjacency_matrix[i, j] > 0
            ]
        )
        self._mip.x = pyo.Var(self._mip.nodes, domain=pyo.Binary)
        self._num_variables += self._num_nodes

    def _create_mip(self) -> None:
        """
        Add constraints and objective function to model.
        """
        print(f"Create {self.mip_model_name.value} model and setting constraints...")

        self._add_constraints_independency()
        self._set_objective()

    def _add_constraints_independency(self) -> None:
        """
        Assert that the independency constraint holds, i. e. that no two nodes that are connected via some edge are
        contained in the independent set.
        """

        def rule(model, i, j):
            return model.x[i] + model.x[j] <= 1

        self._mip.independency = pyo.Constraint(self._mip.edges, rule=rule)

    def _set_objective(self) -> None:
        """
        The objective function, which is the number of nodes in the independent set.
        """

        def rule(model):
            return sum(model.x[i] * self._node_weights[i] for i in self._mip.nodes)

        self._mip.objective = pyo.Objective(rule=rule, sense=pyo.maximize)

    def interpret(self, solution: dict | None) -> dict:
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

        if solution is not None:
            status = "Solution is FEASIBLE"

            interpretation = {"set": [], "value": 0}
            for i in range(self._num_nodes):
                if solution[self._mip.x[i].name] == 1:
                    interpretation["set"].append((i, self._node_weights[i]))
                    interpretation["value"] += self._node_weights[i]
        else:
            status = "Solution is INFEASIBLE"
            interpretation = {}
        infeasiblity_information = ""
        return status, explanation, interpretation, infeasiblity_information
