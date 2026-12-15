import numpy as np
from dimod import CQM, Binary
from yaml import warnings

from qubo_library.enums.modelnames import CQMModelName
from qubo_library.enums.parameters import VehicleRoutingParameter
from qubo_library.model.cqm_models import cqm_model
from qubo_library.model.vehicle_routing_problem import VehicleRoutingProblem


class VehicleRoutingBinaryCQMModel(cqm_model.CQMModel, VehicleRoutingProblem):
    """
    Class for vehicle routing CQM model in a binary fashion. This implementation follows the same idea as the QUBO model.
    A vehicle routing problem is stated as follows. Given a distance matrix A of a set of N destinations, a number of
    vehicles M and a vehicle capacity, the goal is to assign routes to each vehicle such that each stop is covered by exactly one vehicle,
    no vehicle exceeds its capacity and the sum of route lengths is minimal.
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
        self._cqm_model_name = CQMModelName.VEHICLEROUTINGBINARYCQM
        self._model_name = CQMModelName.VEHICLEROUTINGBINARYCQM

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

        # CQM Model
        self._cqm = CQM()

        # Constraints and Objective
        self._create_cqm()

    def _init_variable_space(self) -> None:
        """
        Set the variables for the CQM. MIS variable x[i] = 1 iff node i is contained in the independent set.
        """
        for i in range(1, self._N):
            for j in range(self._M):
                for k in range(self._K):
                    self._x[(i, j, k)] = Binary(f"x_{i}_{j}_{k}")
                    self._num_variables += 1

    def _create_cqm(self) -> None:

        print(f"Create {self.cqm_model_name.value} model and setting constraints...")

        self._add_constraints_destinations_are_served()
        self._add_constraints_transporters_at_one_location()
        self._add_constraints_all_vehicles_used()
        self._add_constraints_destinations_consecutive()
        self._set_objective()

    def _add_constraints_destinations_are_served(self) -> None:
        """
        Assert that every destination (excluding hub 0) is served exactly once.
        """
        for i in range(1, self._N):
            term = sum(
                self._x[(i, j, k)] for j in range(self._M) for k in range(self._K)
            )
            self._cqm.add_constraint(term == 1, label=f"leave_{i}")

    def _add_constraints_transporters_at_one_location(self) -> None:
        """
        Add constraints to ensure that each transporter is at most at one location at any given position (time step).
        For every vehicle and every position, the sum over all destinations (excluding the hub) must be <= 1.
        """
        for j in range(self._M):
            for k in range(self._K):
                term = sum(self._x[(i, j, k)] for i in range(1, self._N))
                self._cqm.add_constraint(
                    term <= 1, label=f"transporter_{j}_pos_{k}_at_one_location"
                )

    def _add_constraints_destinations_consecutive(self) -> None:
        """
        Add constraints to ensure that if some destination is the (k+1)-th destination visited on a
        route, then some destination must be a k-th destination on that route.
        For each vehicle and each position (except the first), the sum of assignments at position k+1
        cannot exceed the sum at position k.
        """
        for j in range(self._M):
            for k in range(self._K - 1):
                sum_k = sum(self._x[(i, j, k)] for i in range(1, self._N))
                sum_k1 = sum(self._x[(i, j, k + 1)] for i in range(1, self._N))
                self._cqm.add_constraint(
                    sum_k1 - sum_k <= 0, label=f"consecutive_{j}_{k}_leqzero"
                )

    def _add_constraints_all_vehicles_used(self) -> None:
        """
        Add constraints to ensure that each vehicle is assigned a first destination (i.e., every vehicle is used).

        Returns
        -------
        None
        """
        for j in range(self._M):
            term = sum(self._x[(i, j, 0)] for i in range(1, self._N))
            self._cqm.add_constraint(term == 1, label=f"vehicle_{j}_first_destination")

    def _set_objective(self) -> None:
        """
        Set the objective function for the CQM model, which is the sum of the route lengths for all vehicles.
        This formulation is adapted for the Constrained Quadratic Model (CQM).

        Returns
        -------
        None
        """
        # First edges: from depot (0) to first destination for each vehicle
        first_edges = sum(
            self._x[(j, r, 0)] * self._distance_matrix[0, j]
            for j in range(1, self._N)
            for r in range(self._M)
        )

        # Inner edges: between consecutive destinations for each vehicle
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

        # Last edges: from last destination back to depot (0) for each vehicle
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

        self._cqm.set_objective(first_edges + inner_edges + last_edges)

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
                interpretation["vehicle_routes"][f"Vehicle_{j}"].append(0)
                for k in range(self._K):
                    for i in range(1, self._N):
                        if solution[str(self._x[(i, j, k)]).split("'")[1]] == 1:
                            interpretation["vehicle_routes"][f"Vehicle_{j}"].append(i)
                interpretation["vehicle_routes"][f"Vehicle_{j}"].append(0)

            interpretation["route_lengths"] = {
                f"Vehicle_{i}": sum(
                    self._distance_matrix[
                        interpretation["vehicle_routes"][f"Vehicle_{i}"][j],
                        interpretation["vehicle_routes"][f"Vehicle_{i}"][j + 1],
                    ]
                    for j in range(
                        len(interpretation["vehicle_routes"][f"Vehicle_{i}"]) - 1
                    )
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
    model = VehicleRoutingBinaryCQMModel(
        distance_matrix=distance_matrix,
        num_vehicles=num_vehicles,
        vehicle_capacity=vehicle_capacity,
    )
    print(model.cqm)
