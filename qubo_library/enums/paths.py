from enum import Enum


class ModelSavePaths(Enum):

    CONTAINERSCHEDULING = "data/usecases/container_scheduling"
    VEHICLEROUTING = "data/usecases/vehicle_routing"
    MAXIMUMINDEPENDENTSET = "data/usecases/independent_set"
    MAXIMUMCUT = "data/usecases/maximum_cut"
    PORTFOLIOOPTIMIZATION = "data/usecases/portfolio_optimization"    
    GENERALQUBO = "data/usecases/general_qubo"
    DUMMY = "data/usecases/dummy"