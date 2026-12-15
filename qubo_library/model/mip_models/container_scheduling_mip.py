import itertools
from collections.abc import Sequence

import pyomo.environ as pyo

from qubo_library.enums.modelnames import MIPModelName
from qubo_library.model.container_scheduling_problem import ContainerSchedulingProblem
from qubo_library.model.mip_models.mip_model import MIPModel


class ContainerSchedulingMIPModel(MIPModel, ContainerSchedulingProblem):
    """
    Class for Container Scheduling Problem. Problem is stated as follows:
    Given a set of containers, each container has a time frame in which it needs to be unloaded.
    Containers can only be unloaded at certain bays and need to be fully unloaded within a certain time frame.
    Containers are grouped and containers of the same group need to be unloaded at bays of the same group.
    The goal is to minimize the makespan, i. e. the time it takes to unload all containers.
    """

    def __init__(
        self,
        num_bays: int,
        T: int,
        container_data: Sequence[list[int, int, int, list[int], list[int]]],
        bay_groups: object,
        problem_instance_id: str = None,
        model_instance_id: str = None,
    ):
        """
        __init__ for the ContainerSchedulingMIPModel class.

        Parameters
        ----------
        num_bays : int
            Number of bays to unload the containers to.
        T : int
            Time horizon, i. e. number of discrete time steps.
        container_data : Sequence[list[int, int, int, list[int], list[int]]]
            A list of data for each container, list entry [a,b,c,D,E] contains informations:
                [a, b]: Time frame container needs to start unloading.
                c: Time container needs to be unloaded fully.
                D: Binary list with bay restriction, i.e. D[i] = 0 if container is not allowed to be unloaded there.
                E: Contains the container groups. Groups of containers must be scheduled to the same bay group.
        bay_groups : object, optional
            _description_, by default None
        problem_instance_id : str, optional
            ID (hash) of the Problem, by default None
        model_instance_id : str, optional
            ID (hash) of the MipModel, by default None
        """
        self._mip_model_name = MIPModelName.CONTAINERSCHEDULINGMIP
        self._model_name = MIPModelName.CONTAINERSCHEDULINGMIP
        self._model_instance_id = model_instance_id
        super().__init__(
            num_bays=num_bays,
            T=T,
            container_data=container_data,
            bay_groups=bay_groups,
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
        Set the variables for the MIP. x_i,j,t means that at bay i, container j is unloaded at time t.
        """
        self._mip.triplets = [
            (i, j, t)
            for i in range(self._num_bays)
            for j in range(self._num_containers)
            for t in range(self._T)
        ]
        self._mip.non_zero_triplets = [
            (i, j, t)
            for (i, j, t) in self._mip.triplets
            if self._container_data[j][0] <= t <= self._container_data[j][1]
            and t + self._container_data[j][2] <= self._T
            and self._container_data[j][3][i] != 0
        ]
        self._mip.containers = pyo.Set(initialize=range(self._num_containers))
        self._mip.bays = pyo.Set(initialize=range(self._num_bays))
        self._mip.times = pyo.Set(initialize=range(self._T))

        self._mip.x = pyo.Var(self._mip.triplets, domain=pyo.Binary)
        for i, j, t in self._mip.triplets:
            if (i, j, t) not in self._mip.non_zero_triplets:
                self._mip.x[i, j, t].fix(0)
        self._num_variables += len(self._mip.triplets)

    def _create_mip(self) -> None:
        """
        Add constraints and objective function to model.
        """

        print(f"Create {self.mip_model_name.value} model and setting constraints...")

        self._add_constraints_every_container_unloaded()
        self._add_constraints_one_container_per_time_and_bay()
        self._add_constraints_bay_and_cargo_grouping()
        self._set_objective()

    def _add_constraints_every_container_unloaded(self) -> None:
        """
        Assert that every container is scheduled, i. e. that x_i,j,t = 1 for exact one t and i and each j.
        """

        def rule(model, j):
            return (
                sum(
                    model.x[i, j, t]
                    for i in range(self._num_bays)
                    for t in range(self._T)
                )
                == 1
            )

        self._mip.every_container_unloaded = pyo.Constraint(
            self._mip.containers, rule=rule
        )
        pass

    def _add_constraints_one_container_per_time_and_bay(self) -> None:
        """
        Assert that no unloading of two or more containers intersect at each bay.
        """

        for i in range(self._num_bays):
            for j in range(self._num_containers):
                for t in range(self._T):
                    for jpr, tpr in itertools.product(
                        range(self._num_containers), range(self._container_data[j][2])
                    ):
                        if jpr != j or tpr != 0:
                            if t + tpr < self._T:
                                self._mip.add_component(
                                    f"One_Container_Per_T_And_B_{i}_{j}_{t}_{jpr}_{tpr}",
                                    pyo.Constraint(
                                        expr=self._mip.x[i, j, t]
                                        + self._mip.x[i, jpr, t + tpr]
                                        <= 1
                                    ),
                                )

    def _add_constraints_bay_and_cargo_grouping(self) -> None:
        """
        Assert that grouped containers get scheduled on bays of the same group.
        """
        for j in range(self._num_containers):
            for a in range(len(self._bay_groups)):
                for b in range(len(self._bay_groups)):
                    if b != a:
                        for bay_a in self._bay_groups[a]:
                            for bay_b in self._bay_groups[b]:
                                for t_a in range(self._T):
                                    for t_b in range(self._T):
                                        for jpr in self._container_data[j][4]:
                                            if jpr != j:
                                                self._mip.add_component(
                                                    f"Bay_and_Cargo_Grouping_{j}_{a}_{b}_{bay_a}_{bay_b}_{t_a}_{t_b}_{jpr}",
                                                    pyo.Constraint(
                                                        expr=self._mip.x[bay_a, j, t_a]
                                                        + self._mip.x[bay_b, jpr, t_b]
                                                        <= 1
                                                    ),
                                                )

    def _set_objective(self) -> None:
        """
        The objective function, which is the sum of the unloading start of each container.
        """

        def rule(model):
            return sum(
                model.x[i, j, t] * t
                for i in range(self._num_bays)
                for j in range(self._num_containers)
                for t in range(self._T)
            )

        self._mip.objective = pyo.Objective(rule=rule, sense=pyo.minimize)

    def interpret(self, solution: dict | None) -> dict:
        """
        Interpret a solution in terms of the Container Scheduling Problem. The solution is a schedule for the containers and bays over the timespan.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        dict
            Readable information about the solution.
        """
        explanation = "The solution is the 'schedule', which is a matrix of size (Number of Bays, Time)."
        explanation += "\n The entry at (i, j) is the number of the container that is in process of unloading at bay i at time j. If the entry is -1, no container is processed at that bay and timeslot."
        explanation += "\n 'makespan_per_bay' contains the makespan for each bay and 'total_makespan' is the maximum of the individual makespans."

        if solution is not None:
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
                for i in range(self._num_bays)
                for j in range(self._num_containers)
                for t in range(self._T)
                if (i, j, t) in self._mip.non_zero_triplets
                and solution[self._mip.x[i, j, t].name] == 1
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
                [interpretation["makespan_per_bay"][i] for i in range(self._num_bays)]
            )
            for i in range(self._num_bays):
                for j in range(self._num_containers):
                    for t in range(self._T):
                        if (i, j, t) in self._mip.non_zero_triplets and solution[
                            self._mip.x[i, j, t].name
                        ] == 1:
                            interpretation["sum_of_container_processing_starts"] += t
        else:
            status = "Solution is INFEASIBLE"
            interpretation = {}
        infeasiblity_information = ""
        return status, explanation, interpretation, infeasiblity_information
