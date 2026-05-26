from enum import Enum


class ContainerSchedulingParameter(Enum):
    NUMBAYS = "num_bays"
    BAYGROUPS = "bay_groups"
    T = "T"
    CONTAINERDATA = "container_data"
    def __str__(self):
        return str(self.value)
        
class MaximumIndependentSetParameter(Enum):
    ADJACENCYMATRIX = "adjacency_matrix"
    NODEWEIGHTS = "node_weights"
    def __str__(self):
        return str(self.value)
        
class MaximumCutParameter(Enum):
    WEIGHTEDADJACENCYMATRIX = "weighted_adjacency_matrix"
    def __str__(self):
        return str(self.value)
    
class PortfolioOptimizationParameter(Enum):
    WEIGHTSVALUES = "weights_values"
    BUDGET  = "budget"
    LEISTUNGSABSCHLAG = "leistungsabschlag"
    VERBUND = "verbund"
    def __str__(self):
        return str(self.value)
        
class VehicleRoutingParameter(Enum):
    DISTANCEMATRIX = "distance_matrix"
    NUMVEHICLES = "num_vehicles"
    VEHICLECAPACITY = "vehicle_capacity"
    def __str__(self):
        return str(self.value)
        
class GeneralQUBOParameter(Enum):
    QUBOMATRIX = "qubo_matrix"
    def __str__(self):
        return str(self.value)
    
class DummyParameter(Enum):
    DUMMYPARAMETER0 = "dummy_parameter_0"
    DUMMYPARAMETER1 = "dummy_parameter_1"
    def __str__(self):
        return str(self.value)