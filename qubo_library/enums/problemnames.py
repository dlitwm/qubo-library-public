from enum import Enum


class ProblemName(Enum):
    CONTAINERSCHEDULINGPROBLEM = "ContainerSchedulingProblem"
    VEHICLEROUTINGPROBLEM = "VehicleRoutingProblem"
    MAXIMUMINDEPENDENTSETPROBLEM = "MaximumIndependentSetProblem"
    MAXIMUMCUTPROBLEM = "MaximumCutProblem"
    PORTFOLIOOPTIMIZATIONPROBLEM = "PortfolioOptimizationProblem"
    GENERALQUBOPROBLEM = "GeneralQuboProblem"
    DUMMYPROBLEM = "DummyProblem"

    def __str__(self):
        return str(self.value)
