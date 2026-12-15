import gurobipy as gp
import numpy as np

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
        problem_instance_id: str = None,
        model_instance_id: str = None,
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
        penalty_factors : Sequence[int]
            Penalty factors for the QUBO model to balance the penalty terms.
        """

        # Basic Data
        self._model_instance_id = model_instance_id
        self._mip_model_name = MIPModelName.VEHICLEROUTINGMIP
        super().__init__(
            distance_matrix, num_vehicles, vehicle_capacity, problem_instance_id
        )

        # Variables
        self._x = None
        self._u = None
        self._num_variables = 0

        # MIP
        self._mip = gp.Model()

        # Building
        self._init_variable_space()
        self._create_mip()

    def _init_variable_space(self) -> None:
        """
        Set the variables for the MIP. VRP variable x[i, j] = 1 if edge (i, j) is traversed by a transporter. VRP
        variable u[i] = k if node i is the k'th visit of some transporter on its tour.
        """

        self._x = self._mip.addVars(self._N, self._N, vtype=gp.GRB.BINARY, name="x")
        self._num_variables += self._N**2
        self._u = self._mip.addVars(range(1, self._N), vtype=gp.GRB.INTEGER, name="u")
        self._num_variables += self._N - 2

    def _create_mip(self) -> None:
        """
        Add constraints and objective function to model.
        """

        print("Create mip model and setting constraints...")

        self._add_constraints_destinations_are_left()
        self._add_constraints_destinations_are_reached()
        self._add_constraints_coupling()
        self._add_constraints_number_transporters()
        self._set_objective()

    def _add_constraints_destinations_are_left(self) -> None:
        """
        Assert that every destination is left exactly once except of the hub 0.
        """
        self._mip.addConstrs(
            (
                sum(self._x[i, j] for j in range(self._N) if j != i) == 1
                for i in range(1, self._N)
            ),
            name="destinations_left",
        )

    def _add_constraints_destinations_are_reached(self) -> None:
        """
        Assert that every destination is reached exactly once except of the hub 0.
        """
        self._mip.addConstrs(
            (
                sum(self._x[i, j] for i in range(self._N) if i != j) == 1
                for j in range(1, self._N)
            ),
            name="destinations_reached",
        )

    def _add_constraints_number_transporters(self) -> None:
        """
        Assert that M transporters leave the hub.
        """

        self._mip.addConstr(
            sum(self._x[0, j] for j in range(1, self._N)) == self._M,
            name="used_transporters",
        )

    def _add_constraints_coupling(self) -> None:
        """
        Assert that the positions for each vehicle are increasing.
        """

        self._mip.addConstrs(
            (
                self._u[i] - self._u[j] + self._K * self._x[i, j] <= self._K - 1
                for i in range(1, self._N)
                for j in range(1, self._N)
                if i != j
            ),
            name="numbers_increasing",
        )

    def _set_objective(self) -> None:
        """
        The objective function, which is the sum of the route lengths of each vehicle.
        """

        self._mip.setObjective(
            sum(
                self._distance_matrix[i, j] * self._x[i, j]
                for i in range(self._N)
                for j in range(self._N)
                if i != j
            )
        )
