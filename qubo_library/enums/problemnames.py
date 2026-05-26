from enum import Enum

# Deine bestehenden Enums (hier als Referenz; importiere sie in deiner Datei)
class ProblemName(Enum):
    CONTAINERSCHEDULINGPROBLEM = "ContainerSchedulingProblem"
    VEHICLEROUTINGPROBLEM = "VehicleRoutingProblem"
    MAXIMUMINDEPENDENTSETPROBLEM = "MaximumIndependentSetProblem"
    MAXIMUMCUTPROBLEM = "MaximumCutProblem"
    PORTFOLIOOPTIMIZATIONPROBLEM = "PortfolioOptimizationProblem"
    GENERALQUBOPROBLEM = "GeneralQuboProblem"
    DUMMYPROBLEM = "DummyProblem"
    def __str__(self): return str(self.value)