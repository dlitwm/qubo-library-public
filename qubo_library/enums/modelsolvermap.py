from enum import Enum
from typing import Union, Set

from qubo_library.enums.problemnames import ProblemName
from qubo_library.enums.solvernames import SolverName
from qubo_library.enums.modelnames import ModelName

from qubo_library.enums.problemmodelmap import ModelKind, _allowed_models_str, is_model_for_problem, model_kind, PROBLEM_MODELS

# 2) Welche Solver können welche Modellarten?
SOLVER_KINDS: dict[SolverName, Set[ModelKind]] = {
    SolverName.GUROBISOLVER:            {ModelKind.MIP},           # klassisch MIP/MIQP
    SolverName.GUROBIQUBOSOLVER:        {ModelKind.QUBO},          # QUBO via Gurobi (z. B. Umformung)
    SolverName.DWAVEQUANTUMSOLVER:      {ModelKind.QUBO},          # BQM/QUBO auf Quantenannealer
    SolverName.DWAVEQUANTUMTEST:        {ModelKind.QUBO},
    SolverName.DWAVEQUANTUMPROTOTYPE23: {ModelKind.QUBO},
    SolverName.SIMULATEDANNEALINGSOLVER:{ModelKind.QUBO},
    SolverName.LEAPHYBRIDBQMSOLVER:     {ModelKind.QUBO},
    SolverName.QAOASOLVER:              {ModelKind.QUBO},
    SolverName.LEAPHYBRIDCQMSOLVER:     {ModelKind.CQM},           # D-Wave Hybrid CQM
}

# Optional: Ausnahmen (bestimmte Modelle trotz Art nicht unterstützt)
# Beispiel: Verbiete BinaryCQM für einen Solver
SOLVER_MODEL_DENYLIST: dict[SolverName, Set[ModelName]] = {
    # SolverName.LEAPHYBRIDCQMSOLVER: {CQMModelName.VEHICLEROUTINGBINARYCQM},
}

# Helferfunktionen
def models_for_problem(p: ProblemName) -> Set[ModelName]:
    return PROBLEM_MODELS.get(p, set()).copy()

def solvers_for_model(m: ModelName) -> Set[SolverName]:
    kind = model_kind(m)
    solvers = {s for s, kinds in SOLVER_KINDS.items() if kind in kinds}
    # Ausnahmen abziehen
    return {s for s in solvers if m not in SOLVER_MODEL_DENYLIST.get(s, set())}

def solvers_for_problem(p: ProblemName) -> Set[SolverName]:
    sols: Set[SolverName] = set()
    for m in models_for_problem(p):
        sols |= solvers_for_model(m)
    return sols

def is_compatible(solver: SolverName, model: ModelName) -> bool:
    
    return (model_kind(model) in SOLVER_KINDS.get(solver, set())
            and model not in SOLVER_MODEL_DENYLIST.get(solver, set()))

def validate_selection(problem: ProblemName, model: ModelName, solver: SolverName) -> bool:
    """
    Validiert (Problem, Modell, Solver) als Kombination.
    Wirft ValueError mit konkreten Hinweisen, falls etwas nicht passt.
    """
    # 1) Problem ↔ Modell
    if not is_model_for_problem(problem, model):
        allowed_models = _allowed_models_str(problem)
        raise ValueError(
            f"Ungültige Kombination: {model.value} gehört nicht zu {problem.value}. "
            f"Erlaubte Modelle: {allowed_models}"
        )
    # 2) Modell ↔ Solver
    if not is_compatible(solver, model):
        allowed_solvers = ", ".join(sorted(s.value for s in solvers_for_model(model)))
        raise ValueError(
            f"Solver {solver.value} unterstützt das Modell {model.value} nicht. "
            f"Mögliche Solver: {allowed_solvers or '—'}"
        )
    return True