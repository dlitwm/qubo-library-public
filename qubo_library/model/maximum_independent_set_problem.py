import numpy as np

from qubo_library.enums.parameters import MaximumIndependentSetParameter
from qubo_library.enums.problemnames import ProblemName
from qubo_library.model.problem import Problem


class MaximumIndependentSetProblem(Problem):
    """Class For Maximum Independent Set Problem."""

    def __init__(
        self,
        adjacency_matrix: np.ndarray,
        node_weights: np.ndarray = None,
        problem_instance_id: str | None = None,
    ):

        # Basic Data
        self._problem_name = ProblemName.MAXIMUMINDEPENDENTSETPROBLEM
        self._problem_instance_id = problem_instance_id

        # Model Data
        self._adjacency_matrix = adjacency_matrix
        self._num_nodes = adjacency_matrix.shape[0]
        self._node_weights = node_weights
        self._model_parameters = {
            MaximumIndependentSetParameter.ADJACENCYMATRIX.value: self._adjacency_matrix,
            MaximumIndependentSetParameter.NODEWEIGHTS.value: self._node_weights,
        }
