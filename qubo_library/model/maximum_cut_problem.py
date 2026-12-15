import numpy as np

from qubo_library.enums.parameters import MaximumCutParameter
from qubo_library.enums.problemnames import ProblemName
from qubo_library.model.problem import Problem


class MaximumCutProblem(Problem):
    """Class For Maximum Cut Problem."""

    def __init__(
        self,
        weighted_adjacency_matrix: np.ndarray,
        problem_instance_id: str | None = None,
    ):

        # Basic Data
        self._problem_name = ProblemName.MAXIMUMCUTPROBLEM
        self._problem_instance_id = problem_instance_id

        # Model Data
        self._weighted_adjacency_matrix = weighted_adjacency_matrix
        self._num_nodes = self._weighted_adjacency_matrix.shape[0]
        self._num_edges = self._num_nodes * (self._num_nodes - 1) // 2
        self._model_parameters = {
            MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value: self._weighted_adjacency_matrix
        }

    def _iter_undirected_edges(self):
        for i in range(self._num_nodes - 1):
            for j in range(i + 1, self._num_nodes):
                yield i, j

    def _undirected_edge_weight(self, i: int, j: int) -> float:
        return 0.5 * float(
            self._weighted_adjacency_matrix[i, j]
            + self._weighted_adjacency_matrix[j, i]
        )
