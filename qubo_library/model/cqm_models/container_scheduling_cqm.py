import warnings
from collections.abc import Sequence

from dimod import BINARY, CQM, Binary, BinaryQuadraticModel

from qubo_library.enums.modelnames import CQMModelName
from qubo_library.model.container_scheduling_problem import ContainerSchedulingProblem
from qubo_library.model.cqm_models.cqm_model import CQMModel


class ContainerSchedulingCQMModel(CQMModel, ContainerSchedulingProblem):
    """
    CQM model for the container scheduling problem.

    The model decides for each container on which bay and at what start time it is
    unloaded, while enforcing time-window, bay-capability, non-overlap and grouping
    constraints.
    """

    def __init__(
        self,
        num_bays: int,
        T: int,
        container_data: Sequence[list[int, int, int, list[int], list[int]]],
        bay_groups: object,
        problem_instance_id: str | None = None,
        model_instance_id: str | None = None,
    ):

        self._model_instance_id = model_instance_id
        self._cqm_model_name = CQMModelName.CONTAINERSCHEDULINGCQM
        self._model_name = CQMModelName.CONTAINERSCHEDULINGCQM

        super().__init__(
            num_bays=num_bays,
            T=T,
            container_data=container_data,
            bay_groups=bay_groups,
            problem_instance_id=problem_instance_id,
        )

        self._x = {}
        self._non_zero_triplets = []
        self._num_variables = 0
        self._init_variable_space()

        self._cqm = CQM()
        self._create_cqm()

    def _init_variable_space(self) -> None:
        """
        Create binary start variables x[i, j, t] for feasible assignments only.
        """
        for i in range(self._num_bays):
            for j in range(self._num_containers):
                earliest_start = self._container_data[j][0]
                latest_start = self._container_data[j][1]
                duration = self._container_data[j][2]
                bay_allowed = self._container_data[j][3][i] != 0

                if not bay_allowed:
                    continue

                for t in range(self._T):
                    if earliest_start <= t <= latest_start and t + duration <= self._T:
                        self._x[(i, j, t)] = Binary(f"x_{i}_{j}_{t}")
                        self._non_zero_triplets.append((i, j, t))
                        self._num_variables += 1

    def _create_cqm(self) -> None:
        print(f"Create {self.cqm_model_name.value} model and setting constraints...")
        self._add_constraints_every_container_unloaded()
        self._add_constraints_one_container_per_time_and_bay()
        self._add_constraints_bay_and_cargo_grouping()
        self._set_objective()

    def _add_constraints_every_container_unloaded(self) -> None:
        """
        Every container must be scheduled exactly once.
        """
        for j in range(self._num_containers):
            variables = [
                self._x[(i, j, t)]
                for i in range(self._num_bays)
                for t in range(self._T)
                if (i, j, t) in self._x
            ]
            if variables:
                self._cqm.add_constraint(
                    sum(variables) == 1, label=f"every_container_unloaded_{j}"
                )
            else:
                empty = BinaryQuadraticModel({}, {}, 0, BINARY)
                self._cqm.add_constraint(
                    empty, sense="==", rhs=1, label=f"every_container_unloaded_{j}"
                )

    def _add_constraints_one_container_per_time_and_bay(self) -> None:
        """
        At each bay and each time step, at most one container can be processed.
        """
        for i in range(self._num_bays):
            for tau in range(self._T):
                active_vars = []
                for j in range(self._num_containers):
                    duration = self._container_data[j][2]
                    for t in range(self._T):
                        if (i, j, t) in self._x and t <= tau < t + duration:
                            active_vars.append(self._x[(i, j, t)])

                if active_vars:
                    self._cqm.add_constraint(
                        sum(active_vars) <= 1,
                        label=f"one_container_per_bay_time_{i}_{tau}",
                    )

    def _add_constraints_bay_and_cargo_grouping(self) -> None:
        """
        Grouped containers must be assigned to the same bay group.
        """
        processed_pairs = set()

        for j in range(self._num_containers):
            for jpr in self._container_data[j][4]:
                if jpr == j:
                    continue

                pair = tuple(sorted((j, jpr)))
                if pair in processed_pairs:
                    continue
                processed_pairs.add(pair)

                for group_idx, bays in enumerate(self._bay_groups):
                    j_vars = [
                        self._x[(bay, pair[0], t)]
                        for bay in bays
                        for t in range(self._T)
                        if (bay, pair[0], t) in self._x
                    ]
                    jpr_vars = [
                        self._x[(bay, pair[1], t)]
                        for bay in bays
                        for t in range(self._T)
                        if (bay, pair[1], t) in self._x
                    ]
                    if not j_vars and not jpr_vars:
                        continue

                    self._cqm.add_constraint(
                        sum(j_vars) - sum(jpr_vars) == 0,
                        label=f"bay_grouping_{pair[0]}_{pair[1]}_{group_idx}",
                    )

    def _set_objective(self) -> None:
        """
        Minimize sum of container start times.
        """
        if self._x:
            self._cqm.set_objective(sum(t * var for (_, _, t), var in self._x.items()))
        else:
            self._cqm.set_objective(BinaryQuadraticModel({}, {}, 0, BINARY))

    def evaluate(self, solution: dict) -> float:
        return self.cqm.objective.energy(solution)

    def interpret(self, solution: dict | None) -> dict:
        explanation = "The solution is the 'schedule', which is a matrix of size (Number of Bays, Time)."
        explanation += "\n The entry at (i, j) is the number of the container that is in process of unloading at bay i at time j. If the entry is -1, no container is processed at that bay and timeslot."
        explanation += "\n 'makespan_per_bay' contains the makespan for each bay and 'total_makespan' is the maximum of the individual makespans."

        if solution is None:
            status = "Solution is INFEASIBLE"
            interpretation = {}
            infeasiblity_information = ""
            return status, explanation, interpretation, infeasiblity_information

        is_feasible = True
        try:
            is_feasible = self.cqm.check_feasible(solution)
        except Exception:
            is_feasible = True

        if not is_feasible:
            status = "Solution is INFEASIBLE"
            interpretation = {}
            infeasiblity_information = ""
            return status, explanation, interpretation, infeasiblity_information

        status = "Solution is FEASIBLE"
        interpretation = {
            "schedule": {},
            "makespan_per_bay": {},
            "total_makespan": 0,
            "sum_of_container_processing_starts": 0,
        }

        schedule = [[-1 for _ in range(self._T)] for _ in range(self._num_bays)]

        non_zero_triplets = [
            (i, j, t)
            for (i, j, t), var in self._x.items()
            if solution.get(var.name, 0) > 0.5
        ]

        for i, j, t in non_zero_triplets:
            for tpr in range(t, min(t + self._container_data[j][2], self._T)):
                schedule[i][tpr] = j

        interpretation["schedule"] = schedule

        for i in range(self._num_bays):
            interpretation["makespan_per_bay"][i] = max(
                [0] + [t for t in range(self._T) if schedule[i][t] != -1]
            )

        interpretation["total_makespan"] = max(
            interpretation["makespan_per_bay"][i] for i in range(self._num_bays)
        )
        interpretation["sum_of_container_processing_starts"] = sum(
            t for (_, _, t) in non_zero_triplets
        )

        infeasiblity_information = ""
        return status, explanation, interpretation, infeasiblity_information

    def get_problem_value(self, solution: dict) -> float:
        if solution is None:
            warnings.warn(
                "Warning: Solution is infeasible. No corresponding CQM value existing."
            )
            return None
        return self.cqm.objective.energy(solution)
