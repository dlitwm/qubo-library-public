import warnings
from typing import List, Sequence, Tuple

import numpy as np
from pyqubo import Binary, UserDefinedExpress

from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.enums.parameters import VehicleRoutingParameter
from qubo_library.model.qubo_models.qubo_model import QUBOModel
from qubo_library.model.vehicle_routing_problem import VehicleRoutingProblem


class VehicleRoutingQUBOModel(QUBOModel, VehicleRoutingProblem):
    """
    Class for vehicle routing QUBO model. A vehicle routing problem is stated as follows. Given a distance matrix A of
    a set of N destinations, a number of vehicles M and a vehicle capacity, the goal is to assign routes to each vehicle
    such that each stop is covered by exactly one vehicle, no vehicle exceeds its capacity and the sum of route
    lengths is minimal.
    """

    def __init__(
        self,
        distance_matrix: np.ndarray,
        num_vehicles: int,
        vehicle_capacity: int,
        penalty_factors: Sequence[int] | None = None,
        problem_instance_id: str = None,
        model_instance_id: str = None,
    ):
        """
        __init__ for the VehicleRoutingQUBOModel class.

        Parameters
        ----------
        distances : np.array
            The distance matrix of the graph.
        num_vehicles : int
            Number of vehicles available.
        vehicle_capacity : int
            Maximum number of stops each vehicle is capable of visiting.
        penalty_factors : Sequence[int], optional
            Penalty factors for the QUBO model to balance the penalty terms.
        problem_instance_id : str, optional
            ID (hash) of the Problem, by default None
        model_instance_id : str, optional
            ID (hash) of the QuboModel, by default None
        """

        # Basic Data
        self._model_instance_id = model_instance_id
        self._qubo_model_name = QUBOModelName.VEHICLEROUTINGQUBO
        self._model_name = QUBOModelName.VEHICLEROUTINGQUBO

        if penalty_factors is None:
            max_distance = max(
                distance_matrix[i, j]
                for i in range(len(distance_matrix))
                for j in range(len(distance_matrix))
            )
            first_stop_penalty = (
                max_distance * (len(distance_matrix) + 1) if max_distance != 0 else 1
            )
            self._penalty_factors = [
                2 * max_distance + 1,
                2 * max_distance + 1,
                max_distance + 1,
                first_stop_penalty,
            ]
        else:
            self._penalty_factors = penalty_factors
        super().__init__(
            distance_matrix=distance_matrix,
            num_vehicles=num_vehicles,
            vehicle_capacity=vehicle_capacity,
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
        Set the variables for the QUBO. VRP variable x[i, j, k] = 1 if destination i is the k'th stop of the route of
        vehicle j. Note that destination 0 is automatically the start point and the end point, thus the stops only
        take place at destinations 1 to N-1.
        """

        for i in range(1, self._N):
            for j in range(self._M):
                for k in range(self._K):
                    self._x[(i, j, k)] = Binary(f"x_{i}_{j}_{k}")
                    self._num_variables += 1

    def _create_qubo_expression(self) -> None:
        """
        Creates the BinaryQuadraticModel that describes the Vehicle Routing Problem. It is the weighted sum of
        the penalty terms, added to the objective function to minimize. The penalty functions and objective function
        are created below.
        """

        print(f"Create {self.qubo_model_name.value} model and setting penalties...")

        default_term = sum(0 * self._x[var] for var in self._x)
        self._penalties = [
            (default_term + self._get_penalty_destinations_are_served())
            .compile()
            .to_bqm(),
            (default_term + self._get_penalty_transporters_only_at_one_location())
            .compile()
            .to_bqm(),
            (default_term + self._get_penalty_destinations_consecutive())
            .compile()
            .to_bqm(),
            (default_term + self._get_penalty_all_vehicles_used()).compile().to_bqm(),
        ]
        self._objective = self._get_objective().compile().to_bqm()
        self._bqm = (
            sum(
                self._penalty_factors[i] * self._penalties[i]
                for i in range(len(self._penalties))
            )
            + self._objective
        )

    def _get_penalty_destinations_are_served(self) -> UserDefinedExpress:
        """
        Assert that each location is visited by exactly one transporter at any time.

        Returns
        -------
        UserDefinedExpress
            The PyQubo Expression object of the term.
        """
        return sum(
            (
                sum(self._x[(i, j, k)] for j in range(self._M) for k in range(self._K))
                - 1
            )
            ** 2
            for i in range(1, self._N)
        )

    def _get_penalty_transporters_only_at_one_location(self) -> UserDefinedExpress:
        """
        Assert that each transporter is at at most one location at any time.

        Returns
        -------
        UserDefinedExpress
            The PyQubo Expression object of the term.
        """
        return sum(
            sum(self._x[(i, j, k)] for i in range(1, self._N))
            * (sum(self._x[(i, j, k)] for i in range(1, self._N)) - 1)
            for j in range(self._M)
            for k in range(self._K)
        )

    def _get_penalty_destinations_consecutive(self) -> UserDefinedExpress:
        """
        Assert that if some destination is the (k+1)-th destination visited on a
        route, then some destination must be a k-th destination on that
        route.

        Returns
        -------
        UserDefinedExpress
            The PyQubo Expression object of the term.
        """

        return sum(
            (
                sum(
                    self._x[(i, j, k)] - self._x[(i, j, k + 1)]
                    for i in range(1, self._N)
                )
            )
            * (
                sum(
                    self._x[(i, j, k)] - self._x[(i, j, k + 1)]
                    for i in range(1, self._N)
                )
                - 1
            )
            for j in range(self._M)
            for k in range(self._K - 1)
        )

    def _get_penalty_all_vehicles_used(self) -> UserDefinedExpress:
        """
        Assert that each vehicle has a first destination.

        Returns
        -------
        UserDefinedExpress
            The PyQubo Expression object of the term.
        """

        return sum(
            (sum(self._x[(i, j, 0)] for i in range(1, self._N)) - 1) ** 2
            for j in range(self._M)
        )

    def _get_objective(self) -> UserDefinedExpress:
        """
        The objective function, which is the sum of the route lengths of each vehicle.

        Returns
        -------
        float
            The PyQubo Expression object of the term.
        """

        first_edges = sum(
            sum(
                self._x[(j, r, 0)] * self._distance_matrix[0, j] for r in range(self._M)
            )
            for j in range(1, self._N)
        )
        inner_edges = sum(
            sum(
                self._x[(ipr, j, k)] * self._x[(i, j, k + 1)]
                for j in range(self._M)
                for k in range(self._K - 1)
            )
            * self._distance_matrix[ipr, i]
            for ipr in range(1, self._N)
            for i in range(1, self._N)
            if i != ipr
        )
        last_edges = sum(
            sum(
                sum(
                    self._x[(ipr, j, k)]
                    * (1 - sum(self._x[(i, j, k + 1)] for i in range(1, self._N)))
                    for k in range(self._K - 1)
                )
                + self._x[(ipr, j, self._K - 1)]
                for j in range(self._M)
            )
            * self._distance_matrix[ipr, 0]
            for ipr in range(1, self._N)
        )
        return first_edges + inner_edges + last_edges

    def interpret(self, solution: dict) -> dict:
        """
        Interpret a solution in terms of the Vehicle Routing Problem. The solution is a set of routes, one for each vehicle.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        dict
            Readable information about the solution.
        """
        explanation = "The solution is a set of routes, one for each vehicle. 'vehicle_routes' contains the nodes visited by each vehicle in the order they are visited."
        explanation += "\n'route_lengths' contains the length of each route. 'sum_of_route_lengths' is the sum of the route lengths and 'maximal_route_length' is the length of the longest route."

        _, penalty_values = self.evaluate(solution)
        if sum(penalty_values) > 0:
            status = "Solution is INFEASIBLE. No interpretation available."
        else:
            status = "Solution is FEASIBLE"

        if sum(penalty_values) == 0:
            interpretation = {
                "vehicle_routes": {},
                "route_lengths": {},
                "sum_of_route_lengths": 0,
                "maximal_route_length": 0,
            }
            for j in range(self._M):
                interpretation["vehicle_routes"].update({f"Vehicle_{j}": []})
                interpretation["vehicle_routes"][f"Vehicle_{j}"].append(0)
                for k in range(self._K):
                    for i in range(1, self._N):
                        if solution[str(self._x[(i, j, k)]).split("'")[1]] == 1:
                            interpretation["vehicle_routes"][f"Vehicle_{j}"].append(i)
                interpretation["vehicle_routes"][f"Vehicle_{j}"].append(0)

                interpretation["route_lengths"].update(
                    {
                        f"Vehicle_{j}": sum(
                            self._distance_matrix[
                                interpretation["vehicle_routes"][f"Vehicle_{j}"][i]
                            ][interpretation["vehicle_routes"][f"Vehicle_{j}"][i + 1]]
                            for i in range(
                                len(interpretation["vehicle_routes"][f"Vehicle_{j}"])
                                - 1
                            )
                        )
                    }
                )
                interpretation["sum_of_route_lengths"] += interpretation[
                    "route_lengths"
                ][f"Vehicle_{j}"]
                interpretation["maximal_route_length"] = max(
                    interpretation["maximal_route_length"],
                    interpretation["route_lengths"][f"Vehicle_{j}"],
                )
        else:
            interpretation = {}
        infeasibility_information = {}
        infeasibility_information.update(
            {
                "Penalty_0: All Destinations served": penalty_values[0],
                "Penalty_1: Vehicles at one location at any time": penalty_values[1],
                "Penalty_2: Destinations consecutively numbered": penalty_values[2],
                "Penalty_3: All vehicles used": penalty_values[3],
            }
        )
        return status, explanation, interpretation, infeasibility_information

    def get_problem_value(self, solution: dict) -> float:
        """
        Return the evaluation on the corresponding MIP model. In this case, the objective values agree.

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
