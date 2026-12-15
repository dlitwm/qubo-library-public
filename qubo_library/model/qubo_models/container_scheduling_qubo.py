import warnings
from collections.abc import Sequence

from pyqubo import Binary, Num, UserDefinedExpress
from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.model.container_scheduling_problem import ContainerSchedulingProblem
from qubo_library.model.qubo_models.qubo_model import QUBOModel


class ContainerSchedulingQUBOModel(QUBOModel, ContainerSchedulingProblem):
    """
    Class for Container Scheduling Problem. Problem is stated as follows:
    """

    def __init__(
        self,
        num_bays: int,
        T: int,
        container_data: Sequence[list[int, int, int, list[int], list[int]]],
        bay_groups: object,
        penalty_factors: Sequence[int] | None = None,
        problem_instance_id: str = None,
        model_instance_id: str = None,
    ):
        """
        __init__ for the ContainerSchedulingQUBOModel class.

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
        penalty_factors : Sequence[int], optional
            Penalty factors for the QUBO model to balance the penalty terms.
        bay_groups : object, optional
            Bays in a group are able to unload multiple bays at once, by default None
        problem_instance_id : str, optional
            ID (hash) of the Problem, by default None
        model_instance_id : str, optional
            ID (hash) of the QuboModel, by default None
        """

        # Basic Data
        self._model_instance_id = model_instance_id
        self._qubo_model_name = QUBOModelName.CONTAINERSCHEDULINGQUBO
        self._model_name = QUBOModelName.CONTAINERSCHEDULINGQUBO

        if penalty_factors is None:
            self._penalty_factors = [T + 1, T + 1, T + 1]
        else:
            self._penalty_factors = penalty_factors
        super().__init__(
            num_bays=num_bays,
            T=T,
            container_data=container_data,
            bay_groups=bay_groups,
            problem_instance_id=problem_instance_id,
        )

        # Variables
        self._x = dict()
        self._num_variables = 0
        self._init_variable_space()

        # QUBO
        self._create_qubo_expression()
        self._num_penalties = len(self._penalties)
        self._qubo_constant = self._bqm.offset

    def _init_variable_space(self) -> None:
        """
        Set the variables for the QUBO. x_i,j,t means that at bay i, container j is unloaded at time t.
        """
        self.constant_zeros = []
        for i in range(self._num_bays):
            for j in range(self._num_containers):
                if self._container_data[j][3][i] == 0:
                    for t in range(self._T):
                        self._x[(i, j, t)] = 0
                        self.constant_zeros.append((i, j, t))
                else:
                    for t in range(self._T):
                        if (
                            self._container_data[j][0]
                            <= t
                            <= self._container_data[j][1]
                            and t + self._container_data[j][2] <= self._T
                        ):
                            self._x[(i, j, t)] = Binary(f"x_{i}_{j}_{t}")
                            self._num_variables += 1
                        else:
                            self._x[(i, j, t)] = 0
                            self.constant_zeros.append((i, j, t))

    def _create_qubo_expression(self) -> None:
        """
        Creates the BinaryQuadraticModel that describes the Container Scheduling problem. It is the weighted sum of
        the penalty terms, added to the objective function to minimize. The penalty functions and objective function
        are created below.
        """

        print(f"Create {self.qubo_model_name.value} model and setting penalties...")

        default_term = Num(0) + sum(0 * self._x[var] for var in self._x)
        self._penalties = [
            (default_term + self._get_penalty_every_container_unloaded())
            .compile()
            .to_bqm(),
            (default_term + self._get_penalty_one_container_per_time_and_bay())
            .compile()
            .to_bqm(),
            (default_term + self._get_penalty_bay_and_cargo_grouping())
            .compile()
            .to_bqm(),
        ]
        self._objective = (default_term + self._get_objective()).compile().to_bqm()
        self._bqm = (
            sum(
                self._penalty_factors[i] * self._penalties[i]
                for i in range(len(self._penalties))
            )
            + self._objective
        )

    def _get_penalty_every_container_unloaded(self) -> UserDefinedExpress:
        """
        Assert that every container is scheduled, i. e. that x_i,j,t = 1 for exact one t and i and each j.

        Returns
        -------
        UserDefinedExpress
            The PyQubo Expression object of the term.
        """

        return sum(
            (
                sum(
                    self._x[(i, j, t)]
                    for i in range(self._num_bays)
                    for t in range(self._T)
                )
                - 1
            )
            ** 2
            for j in range(self._num_containers)
        )

    def _get_penalty_one_container_per_time_and_bay(self) -> UserDefinedExpress:
        """
        Assert that no unloading of two or more containers intersect at each bay.

        Returns
        -------
        UserDefinedExpress
            The PyQubo Expression object of the term.
        """

        return sum(
            sum(
                sum(
                    self._x[(i, j, t)]
                    * sum(
                        sum(
                            self._x[i, jpr, tpr]
                            for tpr in range(
                                t, min(t + self._container_data[j][2], self._T)
                            )
                        )
                        for jpr in range(self._num_containers)
                        if jpr != j
                    )
                    for j in range(self._num_containers)
                )
                for t in range(self._T)
            )
            for i in range(self._num_bays)
        )

    def _get_penalty_bay_and_cargo_grouping(self) -> UserDefinedExpress:
        """
        Assert that grouped containers get scheduled on bays of the same group.

        Returns
        -------
        UserDefinedExpress
            The PyQubo Expression object of the term.
        """

        return sum(
            sum(
                sum(
                    sum(
                        sum(
                            sum(
                                sum(
                                    sum(
                                        self._x[(bay_a, j, t_a)]
                                        * self._x[(bay_b, jpr, t_b)]
                                        for jpr in self._container_data[j][4]
                                        if jpr != j
                                    )
                                    for t_b in range(self._T)
                                )
                                for t_a in range(self._T)
                            )
                            for bay_b in self._bay_groups[b]
                        )
                        for bay_a in self._bay_groups[a]
                    )
                    for b in range(len(self._bay_groups))
                    if b != a
                )
                for a in range(len(self._bay_groups))
            )
            for j in range(self._num_containers)
        )

    def _get_objective(self) -> UserDefinedExpress:
        """
        The objective function.

        Returns
        -------
        UserDefinedExpress
            The PyQubo Expression object of the term.
        """

        return sum(
            sum(
                sum(t * self._x[i, j, t] for i in range(self._num_bays))
                for j in range(self._num_containers)
            )
            for t in range(self._T)
        )

    def interpret(self, solution: dict) -> dict:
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

        _, penalty_values = self.evaluate(solution)
        if sum(penalty_values) > 0:
            status = "Solution is INFEASIBLE. No interpretation available."
        else:
            status = "Solution is FEASIBLE"

        if sum(penalty_values) == 0:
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
                if (i, j, t) not in self.constant_zeros
                and solution[str(self._x[i, j, t]).split("'")[1]] == 1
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
                        if (i, j, t) not in self.constant_zeros and solution[
                            str(self._x[i, j, t]).split("'")[1]
                        ] == 1:
                            interpretation["sum_of_container_processing_starts"] += t

        else:
            interpretation = {}
        infeasibility_information = {}
        infeasibility_information.update(
            {
                "Penalty_0: Every Container is Unloaded": penalty_values[0],
                "Penalty_1: No Process overlapping at any bay": penalty_values[1],
                "Penalty_2: Grouping of bays and containers": penalty_values[2],
            }
        )
        return status, explanation, interpretation, infeasibility_information

    def get_problem_value(self, solution: dict) -> float:
        """
        Return the evaluation on the corresponding MIP model. In this case, its the negation of
        the objective value.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        float
            The objective value as returned by the MIP for comparison.
        """

        val, penalties = self.evaluate(solution)
        if sum(penalties) > 0:
            warnings.warn(
                "Warning: Solution is infeasible. No corresponding MIP value existing."
            )

        return val
