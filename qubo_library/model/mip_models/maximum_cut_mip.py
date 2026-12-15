import numpy as np
import pyomo.environ as pyo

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
        weighted_adjacency_matrix: np.ndarray,
        problem_instance_id: str = None,
        model_instance_id: str = None,
    ):
        """
        __init__ for the MaximumCutMIPModel class.

        Parameters
        ----------
        weighted_adjacency_matrix : np.array
            Adjacency matrix for Graph G where entry (i, j) is the weight of edge (i, j).
        problem_instance_id : str, optional
            ID (hash) of the Problem, by default None
        model_instance_id : str, optional
            ID (hash) of the MipModel, by default None
        """

        # Basic Data
        self._mip_model_name = MIPModelName.MAXIMUMCUTMIP
        self._model_name = MIPModelName.MAXIMUMCUTMIP
        self._model_instance_id = model_instance_id
        super().__init__(
            weighted_adjacency_matrix=weighted_adjacency_matrix,
            problem_instance_id=problem_instance_id,
        )

        # Variables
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
        self._mip.nodes = pyo.Set(initialize=range(self._num_nodes))
        self._mip.edges = pyo.Set(
            initialize=[
                (i, j)
                for i in range(self._num_nodes - 1)
                for j in range(i + 1, self._num_nodes)
            ]
        )

        self._mip.x = pyo.Var(self._mip.nodes, domain=pyo.Binary)
        self._num_variables += self._num_nodes
        self._mip.y = pyo.Var(self._mip.edges, domain=pyo.Binary)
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

        print(f"Create {self.mip_model_name.value} model and setting constraints...")

        self._add_constraints_bound_y_above()
        self._add_constraints_bound_y_diff_above()
        self._add_constraints_bound_y_diff_below_abs_positive()
        self._add_constraints_bound_y_diff_below_abs_negative()
        self._set_objective()

    def _add_constraints_bound_y_above(self) -> None:
        """
        Ensure that y[i, j] = 0 if x[i] = x[j] = 0
        """

        def rule(model, i, j):
            return model.y[i, j] <= model.x[i] + model.x[j]

        self._mip.constraint_bound_y_above = pyo.Constraint(self._mip.edges, rule=rule)

    def _add_constraints_bound_y_diff_above(self) -> None:
        """
        Ensure that y[i, j] = 0 if x[i] = x[j] = 1
        """

        def rule(model, i, j):
            return model.y[i, j] <= 2 - model.x[i] - model.x[j]

        self._mip.constraint_bound_y_diff_above = pyo.Constraint(
            self._mip.edges, rule=rule
        )

    def _add_constraints_bound_y_diff_below_abs_negative(self) -> None:
        """
        Ensure that y[i, j] = 1 if x[i] = 1 and x[j] = 0
        """

        def rule(model, i, j):
            return model.y[i, j] >= model.x[i] - model.x[j]

        self._mip.constraint_bound_y_diff_below_abs_negative = pyo.Constraint(
            self._mip.edges, rule=rule
        )

    def _add_constraints_bound_y_diff_below_abs_positive(self) -> None:
        """
        Ensure that y[i, j] = 1 if x[i] = 0 and x[j] = 1
        """

        def rule(model, i, j):
            return model.y[i, j] >= model.x[j] - model.x[i]

        self._mip.constraint_bound_y_diff_below_abs_positive = pyo.Constraint(
            self._mip.edges, rule=rule
        )

    def _set_objective(self) -> None:
        """
        The objective function, which is the sum of the weights between nodes in set 0 and nodes in set 1.
        """

        def rule(model):
            return sum(
                self._undirected_edge_weight(i, j) * model.y[i, j]
                for i, j in self._iter_undirected_edges()
            )

        self._mip.objective = pyo.Objective(rule=rule, sense=pyo.maximize)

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

                if solution[self._mip.x[i].name] == 1:
                    interpretation["set_0"].append(i)
                else:
                    interpretation["set_1"].append(i)
            for i, j in self._iter_undirected_edges():
                if solution[self._mip.y[i, j].name] == 1:
                    interpretation["cut_edges"].append(
                        ((i, j), self._undirected_edge_weight(i, j))
                    )
                    interpretation["cut_value"] += self._undirected_edge_weight(i, j)
        else:
            status = "Solution is INFEASIBLE"
            interpretation = {}
        infeasiblity_information = ""
        return status, explanation, interpretation, infeasiblity_information
