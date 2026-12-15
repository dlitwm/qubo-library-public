import itertools
from collections.abc import Sequence

from qubo_library.enums.parameters import ContainerSchedulingParameter
from qubo_library.enums.problemnames import ProblemName
from qubo_library.model.problem import Problem


class ContainerSchedulingProblem(Problem):
    """Class for Container Scheduling Problem."""

    def __init__(
        self,
        num_bays: int,
        T: int,
        container_data: Sequence[list[int, int, int, list[int], list[int]]],
        bay_groups: object,
        problem_instance_id: str | None = None,
    ):

        # Basic Data
        self._problem_name = ProblemName.CONTAINERSCHEDULINGPROBLEM
        self._problem_instance_id = problem_instance_id

        # Problem Data
        self._num_bays = num_bays
        self._bay_groups = []
        if bay_groups is None or len(bay_groups) == 0:
            self._bay_groups = [[i] for i in range(self._num_bays)]
        else:
            assert sorted(list(itertools.chain.from_iterable(bay_groups))) == [
                i for i in range(self._num_bays)
            ], "Bay grouping must be a partition of all bays."
            self._bay_groups = bay_groups
        self._T = T
        self._container_data = container_data
        self._num_containers = len(self._container_data)
        self._model_parameters = {
            ContainerSchedulingParameter.NUMBAYS.value: self._num_bays,
            ContainerSchedulingParameter.BAYGROUPS.value: self._bay_groups,
            ContainerSchedulingParameter.T.value: self._T,
            ContainerSchedulingParameter.CONTAINERDATA.value: self._container_data,
        }
