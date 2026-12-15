import re

import numpy as np
import pyomo.environ as pyo

from qubo_library.enums.modelnames import MIPModelName
from qubo_library.model.mip_models.mip_model import MIPModel
from qubo_library.model.vehicle_routing_problem import VehicleRoutingProblem


class VehicleRoutingMIPModel(MIPModel, VehicleRoutingProblem):
    """
    Class for vehicle routing MIP model. A vehicle routing problem is stated as follows. Given a distance matrix A of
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
        self._mip_model_name = MIPModelName.VEHICLEROUTINGMIP
        self._model_name = MIPModelName.VEHICLEROUTINGMIP
        super().__init__(
            distance_matrix=distance_matrix,
            num_vehicles=num_vehicles,
            vehicle_capacity=vehicle_capacity,
            problem_instance_id=problem_instance_id,
        )

        # Variables
        self._x = None
        self._u = None
        self._num_variables = 0

        # MIP
        self._mip = pyo.ConcreteModel()

        # Building
        self._init_variable_space()
        self._create_mip()

    def _init_variable_space(self) -> None:
        """
        Set the variables for the MIP. VRP variable x[i, j] = 1 if edge (i, j) is traversed by a transporter. VRP
        variable u[i] = k if node i is the k'th visit of some transporter on its tour.
        """

        self._mip.connections = pyo.Set(
            initialize=[(i, j) for i in range(self._N) for j in range(self._N)]
        )
        self._mip.connections_without_loops_and_hub = pyo.Set(
            initialize=[
                (i, j) for i in range(1, self._N) for j in range(1, self._N) if i != j
            ]
        )
        self._mip.connections_without_loops = pyo.Set(
            initialize=[
                (i, j) for i in range(self._N) for j in range(self._N) if i != j
            ]
        )
        self._mip.x = pyo.Var(self._mip.connections_without_loops, domain=pyo.Binary)
        self._num_variables += self._N**2 - self._N

        self._mip.nodes_without_hub = pyo.Set(initialize=range(1, self._N))
        self._mip.u = pyo.Var(
            self._mip.nodes_without_hub,
            domain=pyo.NonNegativeIntegers,
            bounds=(0, self._K - 1),
        )
        self._num_variables += len(self._mip.u)

    def _create_mip(self) -> None:
        """
        Add constraints and objective function to model.
        """

        print(f"Create {self.mip_model_name.value} model and setting constraints...")

        self._add_constraints_destinations_are_left()
        self._add_constraints_destinations_are_reached()
        self._add_constraints_coupling()
        self._add_constraints_number_transporters()
        self._set_objective()

    def _add_constraints_destinations_are_left(self) -> None:
        """
        Assert that every destination is left exactly once except of the hub 0.
        """

        def rule(model, i):
            return sum(model.x[i, j] for j in range(self._N) if j != i) == 1

        self._mip.destinations_left = pyo.Constraint(
            self._mip.nodes_without_hub, rule=rule
        )

    def _add_constraints_destinations_are_reached(self) -> None:
        """
        Assert that every destination is reached exactly once except of the hub 0.
        """

        def rule(model, j):
            return sum(model.x[i, j] for i in range(self._N) if i != j) == 1

        self._mip.destinations_reached = pyo.Constraint(
            self._mip.nodes_without_hub, rule=rule
        )

    def _add_constraints_number_transporters(self) -> None:
        """
        Assert that M transporters leave the hub.
        """

        def rule(model):
            return sum(model.x[0, j] for j in range(1, self._N)) == self._M

        self._mip.used_transporters = pyo.Constraint(rule=rule)

    def _add_constraints_coupling(self) -> None:
        """
        Assert that the positions for each vehicle are increasing.
        """

        def rule(model, i, j):
            return model.u[i] - model.u[j] + self._K * model.x[i, j] <= self._K - 1

        self._mip.numbers_increasing = pyo.Constraint(
            self._mip.connections_without_loops_and_hub, rule=rule
        )

    def _set_objective(self) -> None:
        """
        The objective function, which is the sum of distances of all routes.
        """

        def rule(model):
            return sum(
                self._distance_matrix[i, j] * model.x[i, j]
                for i in range(self._N)
                for j in range(self._N)
                if i != j
            )

        self._mip.objective = pyo.Objective(rule=rule, sense=pyo.minimize)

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
