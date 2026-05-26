from enum import Enum


class SolverName(Enum):

    GUROBISOLVER = "GurobiSolver"
    DWAVEQUANTUMSOLVER = "DWaveQuantumSolver"
    DWAVEQUANTUMTEST = "DWaveQuantumTest"
    DWAVEQUANTUMPROTOTYPE23 = "DWaveQuantumPrototype23"
    GUROBIQUBOSOLVER = "GurobiQUBOSolver"
    SIMULATEDANNEALINGSOLVER = "SimulatedAnnealingSolver"
    LEAPHYBRIDBQMSOLVER = "LeapHybridBQMSolver"
    QAOASOLVER = "QAOASolver"
    LEAPHYBRIDCQMSOLVER = "LeapHybridCQMSolver"
    
    def __str__(self):
        return str(self.value)