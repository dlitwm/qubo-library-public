from enum import Enum

class ModelName(Enum):
    pass
    
class QUBOModelName(ModelName):
    
    CONTAINERSCHEDULINGQUBO = "ContainerSchedulingQUBO"
    VEHICLEROUTINGQUBO = "VehicleRoutingQUBO"
    MAXIMUMINDEPENDENTSETQUBO = "MaximumIndependentSetQUBO"
    MAXIMUMCUTQUBO = "MaximumCutQUBO"
    PORTFOLIOOPTIMIZATIONQUBO = "PortfolioOptimizationQUBO"
    GENERALQUBO = "GeneralQuboQUBO"
    DUMMYQUBO = "DummyQubo"
    def __str__(self):
        return str(self.value)
    
class MIPModelName(ModelName): 
       
    CONTAINERSCHEDULINGMIP = "ContainerSchedulingMIP"
    VEHICLEROUTINGMIP = "VehicleRoutingMIP"
    VEHICLEROUTINGBINARYMIP = "VehicleRoutingBinaryMIP"
    MAXIMUMINDEPENDENTSETMIP = "MaximumIndependentSetMIP"
    MAXIMUMCUTMIP = "MaximumCutMIP"
    PORTFOLIOOPTIMIZATIONMIP = "PortfolioOptimizationMIP"
    GENERALQUBOMIP = "GeneralQuboMIP"
    DUMMYMIP = "DummyMIP"
    def __str__(self):
        return str(self.value)    
    
class CQMModelName(ModelName): 
       
    CONTAINERSCHEDULINGCQM = "ContainerSchedulingCQM"
    VEHICLEROUTINGCQM = "VehicleRoutingCQM"
    VEHICLEROUTINGBINARYCQM = "VehicleRoutingBinaryCQM"
    MAXIMUMINDEPENDENTSETCQM = "MaximumIndependentSetCQM"
    MAXIMUMCUTCQM = "MaximumCutCQM"
    PORTFOLIOOPTIMIZATIONCQM = "PortfolioOptimizationCQM"
    GENERALQUBOCQM = "GeneralQuboCQM"
    DUMMYCQM = "DummyCQM"
    def __str__(self):
        return str(self.value)
    