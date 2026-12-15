from enum import Enum

from qubo_library.enums.solvernames import SolverName


class SolverType(Enum):

    MIP = [SolverName.GUROBISOLVER.value, SolverName.GUROBIQUBOSOLVER.value]
    QUBO = [
        SolverName.DWAVEQUANTUMSOLVER.value,
        SolverName.DWAVEQUANTUMPROTOTYPE23.value,
        SolverName.SIMULATEDANNEALINGSOLVER.value,
        SolverName.LEAPHYBRIDBQMSOLVER.value,
        SolverName.QAOASOLVER.value,
    ]
    CQM = [SolverName.LEAPHYBRIDCQMSOLVER.value]
