import numpy as np

from qubo_library.enums.parameters import VehicleRoutingParameter
from qubo_library.enums.problemnames import ProblemName
from qubo_library.model.problem import Problem


class VehicleRoutingProblem(Problem):
    """Class for Vehicle Routing Problem."""

    def __init__(
        self,
        distance_matrix: np.ndarray,
        num_vehicles: int,
        vehicle_capacity: int,
        problem_instance_id: str = None,
    ):

        # Basic Data
        self._problem_name = ProblemName.VEHICLEROUTINGPROBLEM
        self._problem_instance_id = problem_instance_id

        # Model Data
        self._distance_matrix = distance_matrix
        self._N = len(distance_matrix)
        self._M = num_vehicles
        self._K = min(vehicle_capacity, len(distance_matrix) - num_vehicles)
        self._model_parameters = {
            VehicleRoutingParameter.DISTANCEMATRIX.value: self._distance_matrix,
            VehicleRoutingParameter.NUMVEHICLES.value: num_vehicles,
            VehicleRoutingParameter.VEHICLECAPACITY.value: vehicle_capacity,
        }
