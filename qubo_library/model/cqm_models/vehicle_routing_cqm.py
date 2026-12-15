# TODO implement CQM model functionality
import re

import numpy as np
from dimod import CQM, Binary, Integer
from yaml import warnings

from qubo_library.enums.modelnames import CQMModelName, ModelName
from qubo_library.enums.parameters import VehicleRoutingParameter
from qubo_library.model.cqm_models.cqm_model import CQMModel
from qubo_library.model.vehicle_routing_problem import VehicleRoutingProblem


class VehicleRoutingCQMModel(CQMModel, VehicleRoutingProblem):
    """
    Class for vehicle routing CQM model. A vehicle routing problem is stated as follows. Given a distance matrix A of
    a set of N destinations, a number of vehicles M and a vehicle capacity, the goal is to assign routes to each vehicle
    such that each stop is covered by exactly one vehicle, no vehicle exceeds its capacity and the sum of route
    lengths is minimal.
    """

    def __init__(
        self,
        distance_matrix: np.array,
        num_vehicles: int,
        vehicle_capacity: int,
        problem_instance_id: str | None = None,
        model_instance_id: str | None = None,
    ):
        """
        __init__ for the VehicleRoutingMIPModel class.

        Parameters
        ----------
        distances : np.array
            The distance matrix of the graph.
        number_vehicles : int
            Number of vehicles available.
        vehicle_capacity : int
            Maximum number of stops each vehicle is capable of visiting.
        problem_instance_id : str, optional
            ID (hash) of the Problem, by default None
        model_instance_id : str, optional
            ID (hash) of the MipModel, by default None
        """

        # Basic Data
        self._model_instance_id = model_instance_id
        self._cqm_model_name = CQMModelName.VEHICLEROUTINGCQM
        self._model_name = CQMModelName.VEHICLEROUTINGCQM
        super().__init__(
            distance_matrix=distance_matrix,
            num_vehicles=num_vehicles,
            vehicle_capacity=vehicle_capacity,
            problem_instance_id=problem_instance_id,
        )

        # Variables
        self._x = dict()
        self._u = dict()
        self._num_variables = 0
        self._init_variable_space()

        # CQM Model
        self._cqm = CQM()

        # Constraints and Objective
        self._create_cqm()

    def _init_variable_space(self) -> None:
        """
        Set the variables for the CQM. MIS variable x[i] = 1 iff node i is contained in the independent set.
        """

        for i in range(self._N):
            for j in range(self._N):
                if i != j:
                    self._x[(i, j)] = Binary(f"x_{i}_{j}")
                    self._num_variables += 1

        for i in range(1, self._N):
            self._u[i] = Integer(f"u_{i}", lower_bound=0, upper_bound=self._K - 1)
            self._num_variables += 1

    def _create_cqm(self) -> None:

        print(f"Create {self.cqm_model_name.value} model and setting constraints...")

        self._add_constraints_destinations_are_left()
        self._add_constraints_destinations_are_reached()
        self._add_constraints_number_transporters()
        self._add_constraints_coupling()
        self._set_objective()

    def _add_constraints_destinations_are_left(self) -> None:
        """
        Assert that every destination (excluding hub 0) is left exactly once.
        """
        for i in range(1, self._N):
            term = sum(self._x[(i, j)] for j in range(self._N) if j != i)
            self._cqm.add_constraint(term == 1, label=f"leave_{i}")

    def _add_constraints_destinations_are_reached(self) -> None:
        """
        Assert that every destination (excluding hub 0) is reached exactly once.
        """
        for j in range(1, self._N):
            term = sum(self._x[(i, j)] for i in range(self._N) if i != j)
            self._cqm.add_constraint(term == 1, label=f"reach_{j}")

    def _add_constraints_number_transporters(self) -> None:
        """
        Assert that M transporters leave the hub.
        """
        # Variables involving the hub (0, j) are not defined in _init_variable_space.
        # If they exist, add the constraint; otherwise warn and skip.
        hub_arcs = [(0, j) for j in range(1, self._N) if (0, j) in self._x]
        if hub_arcs:
            term = sum(self._x[(0, j)] for _, j in hub_arcs)
            self._cqm.add_constraint(term == self._M, label="used_transporters")
        else:
            warnings.warn(
                "Hub-to-destination variables (0, j) not defined; skipping transporter count constraint."
            )

    def _add_constraints_coupling(self) -> None:
        """
        Assert that the positions for each vehicle are increasing (MTZ coupling).
        """
        for i in range(1, self._N):
            for j in range(1, self._N):
                if i != j:
                    term = self._u[i] - self._u[j] + self._K * self._x[(i, j)]
                    self._cqm.add_constraint(term <= self._K - 1, label=f"mtz_{i}_{j}")

    def _set_objective(self) -> None:
        """
        The objective function, which is the sum of distances of all routes.
        """
        obj = sum(
            self._distance_matrix[i, j] * self._x[(i, j)] for (i, j) in self._x.keys()
        )
        self._cqm.set_objective(obj)

    def evaluate(self, solution: dict) -> float:
        """
        Evaluate a solution on the objective.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        float
            The value of the solution on the objective.
        """
        return self.cqm.objective.energy(solution)

    def interpret(self, solution: dict | None) -> dict:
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

        if solution is not None:
            status = "Solution is FEASIBLE"
            interpretation = {
                "vehicle_routes": {},
                "route_lengths": {},
                "sum_of_route_lengths": 0,
                "maximal_route_length": 0,
            }
            for j in range(self._M):
                interpretation["vehicle_routes"].update({f"Vehicle_{j}": []})

            result_mat = []
            routes = []
            for varname in solution:
                if solution[varname] and "x" in varname:
                    result_mat.append(list(map(int, re.findall(r"\d+", varname))))

            next_vert = dict()
            starts = []
            for key in result_mat:
                if key[0] == 0:
                    starts.append(key[1])
                else:
                    next_vert[key[0]] = key[1]
            for s in starts:
                new_route = [s]
                curVert = s
                crit = True
                emergencyCounter = 0
                while crit:
                    next = next_vert[curVert]
                    print(next)
                    if next > 0.5:
                        new_route.append(next)
                        curVert = next
                        emergencyCounter += 1
                    else:
                        crit = False
                    if emergencyCounter > len(next_vert):
                        crit = False
                routes.append(new_route)

                for i in range(len(routes)):
                    interpretation["vehicle_routes"][f"Vehicle_{i}"] = (
                        [0] + routes[i] + [0]
                    )

            interpretation["route_lengths"] = {
                f"Vehicle_{i}": sum(
                    [
                        self._distance_matrix[
                            interpretation["vehicle_routes"][f"Vehicle_{i}"][j],
                            interpretation["vehicle_routes"][f"Vehicle_{i}"][j + 1],
                        ]
                        for j in range(
                            len(interpretation["vehicle_routes"][f"Vehicle_{i}"]) - 1
                        )
                    ]
                )
                for i in range(len(interpretation["vehicle_routes"]))
            }
            interpretation["sum_of_route_lengths"] = sum(
                interpretation["route_lengths"].values()
            )
            interpretation["maximal_route_length"] = max(
                interpretation["route_lengths"].values()
            )
        else:
            status = "Solution is INFEASIBLE"
            interpretation = {}
        infeasiblity_information = ""
        return status, explanation, interpretation, infeasiblity_information

    def get_problem_value(self, solution: dict) -> float:
        """
        Return the evaluation on the corresponding CQM model. In this case, its the negation of
        the objective value.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        float
            The objective value as returned by the CQM for comparison.
        """

        if solution is not None:
            val = self.cqm.objective.energy(solution)
        else:
            val = None
            warnings.warn(
                "Warning: Solution is infeasible. No corresponding CQM value existing."
            )

        return val


if __name__ == "__main__":
    # build a test instance
    distance_matrix = np.array(
        [[0, 10, 15, 20], [10, 0, 35, 25], [15, 35, 0, 30], [20, 25, 30, 0]]
    )
    num_vehicles = 2
    vehicle_capacity = 3
    model = VehicleRoutingCQMModel(
        distance_matrix=distance_matrix,
        num_vehicles=num_vehicles,
        vehicle_capacity=vehicle_capacity,
    )
    print(model.cqm)
