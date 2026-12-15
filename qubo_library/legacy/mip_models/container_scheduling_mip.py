import itertools
from collections.abc import Sequence
from typing import Tuple

import gurobipy as gp
import numpy as np

from qubo_library.enums.modelnames import MIPModelName
from qubo_library.model.container_scheduling_problem import ContainerSchedulingProblem
from qubo_library.model.mip_models.mip_model import MIPModel


class ContainerSchedulingMIPModel(MIPModel, ContainerSchedulingProblem):
    """
    Class for Container Scheduling Problem. Problem is stated as follows:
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

        """
        self._mip_model_name = MIPModelName.CONTAINERSCHEDULINGMIP
        self._model_instance_id = model_instance_id
        super().__init__(num_bays, T, container_data, bay_groups, problem_instance_id)

        # Variables
        self._x = [
            [[0 for _ in range(self._T)] for _ in range(self._num_containers)]
            for _ in range(self._num_bays)
        ]
        self._num_variables = 0

        # MIP
        self._mip = gp.Model()

        # Building
        self._init_variable_space()
        self._create_mip()

    def _init_variable_space(self) -> None:
        """
        Set the variables for the MIP. x_i,j,t means that at bay i, container j is unloaded at time t.
        """

        for i in range(self._num_bays):
            for j in range(self._num_containers):
                if self._container_data[j][3][i] == 0:
                    for t in range(self._T):
                        self._x[i][j][t] = 0
                else:
                    for t in range(self._T):
                        if (
                            self._container_data[j][0]
                            <= t
                            <= self._container_data[j][1]
                            and t + self._container_data[j][2] <= self._T
                        ):
                            self._x[i][j][t] = self._mip.addVar(
                                vtype=gp.GRB.BINARY, name=f"x_{i}_{j}_{t}"
                            )
                            self._num_variables += 1
                        else:
                            self._x[i][j][t] = 0

    def _create_mip(self) -> None:
        """
        Add constraints and objective function to model.
        """

        print("Create mip model and setting constraints...")

        self._add_constraints_every_container_unloaded()
        self._add_constraints_one_container_per_time_and_bay()
        self._add_constraints_bay_and_cargo_grouping()
        self._set_objective()

    def _add_constraints_every_container_unloaded(self) -> None:
        """
        Assert that every container is scheduled, i. e. that x_i,j,t = 1 for exact one t and i and each j.
        """

        self._mip.addConstrs(
            (
                sum(
                    self._x[i][j][t]
                    for i in range(self._num_bays)
                    for t in range(self._T)
                )
                == 1
                for j in range(self._num_containers)
            ),
            "Each_Container_Unloaded",
        )

    def _add_constraints_one_container_per_time_and_bay(self) -> None:
        """
        Assert that no unloading of two or more containers intersect at each bay.
        """

        self._mip.addConstrs(
            (
                self._x[i][j][t] + self._x[i][jpr][t + tpr] <= 1
                for i in range(self._num_bays)
                for j in range(self._num_containers)
                for t in range(self._T)
                for jpr, tpr in itertools.product(
                    range(self._num_containers), range(self._container_data[j][2])
                )
                if ((jpr != j or tpr != 0) and t + tpr < self._T)
            ),
            "One_Container_Per_T_And_B",
        )

    def _add_constraints_bay_and_cargo_grouping(self) -> None:
        """
        Assert that grouped containers get scheduled on bays of the same group.
        """

        self._mip.addConstrs(
            (
                self._x[bay_a][j][t_a] + self._x[bay_b][jpr][t_b] <= 1
                for j in range(self._num_containers)
                for a in range(len(self._bay_groups))
                for b in range(len(self._bay_groups))
                if b != a
                for bay_a in self._bay_groups[a]
                for bay_b in self._bay_groups[b]
                for t_a in range(self._T)
                for t_b in range(self._T)
                for jpr in self._container_data[j][4]
                if jpr != j
            ),
            "Bay_and_Cargo_Grouping",
        )

    def _set_objective(self) -> None:
        """
        The objective function, which is the sum of the unloading start of each container.
        """

        self._mip.setObjective(
            sum(
                self._x[i][j][t] * t
                for i in range(self._num_bays)
                for j in range(self._num_containers)
                for t in range(self._T)
            )
        )
