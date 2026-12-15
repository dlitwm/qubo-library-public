
from qubo_library.enums.modelnames import ModelName
from qubo_library.enums.problemmodelmap import (
    PROBLEM_MODELS,
    ModelKind,
    _allowed_models_str,
    is_model_for_problem,
    model_kind,
)
from qubo_library.enums.problemnames import ProblemName
from qubo_library.enums.solvernames import SolverName

# Supported model types for each solver.
SOLVER_KINDS: dict[SolverName, set[ModelKind]] = {
    SolverName.GUROBISOLVER: {ModelKind.MIP},  # classical MIP/MIQP
    SolverName.GUROBIQUBOSOLVER: {ModelKind.QUBO},  # QUBO via Gurobi
    SolverName.DWAVEQUANTUMSOLVER: {ModelKind.QUBO},  # BQM/QUBO on a quantum annealer
    SolverName.DWAVEQUANTUMTEST: {ModelKind.QUBO},
    SolverName.DWAVEQUANTUMPROTOTYPE23: {ModelKind.QUBO},
    SolverName.SIMULATEDANNEALINGSOLVER: {ModelKind.QUBO},
    SolverName.LEAPHYBRIDBQMSOLVER: {ModelKind.QUBO},
    SolverName.QAOASOLVER: {ModelKind.QUBO},
    SolverName.LEAPHYBRIDCQMSOLVER: {ModelKind.CQM},  # D-Wave Hybrid CQM
}

# Optional exceptions for models unsupported by a solver.
# Example: exclude BinaryCQM for a solver.
SOLVER_MODEL_DENYLIST: dict[SolverName, set[ModelName]] = {
    # SolverName.LEAPHYBRIDCQMSOLVER: {CQMModelName.VEHICLEROUTINGBINARYCQM},
}


# Compatibility helpers
def models_for_problem(p: ProblemName) -> set[ModelName]:
    return PROBLEM_MODELS.get(p, set()).copy()


def solvers_for_model(m: ModelName) -> set[SolverName]:
    kind = model_kind(m)
    solvers = {s for s, kinds in SOLVER_KINDS.items() if kind in kinds}
    # Exclude exceptions.
    return {s for s in solvers if m not in SOLVER_MODEL_DENYLIST.get(s, set())}


def solvers_for_problem(p: ProblemName) -> set[SolverName]:
    sols: set[SolverName] = set()
    for m in models_for_problem(p):
        sols |= solvers_for_model(m)
    return sols


def is_compatible(solver: SolverName, model: ModelName) -> bool:

    return model_kind(model) in SOLVER_KINDS.get(
        solver, set()
    ) and model not in SOLVER_MODEL_DENYLIST.get(solver, set())


def validate_selection(
    problem: ProblemName, model: ModelName, solver: SolverName
) -> bool:
    """
    Validate a problem, model, and solver combination.
    Raise ValueError with details if the combination is invalid.
    """
    # 1) Problem and model
    if not is_model_for_problem(problem, model):
        allowed_models = _allowed_models_str(problem)
        raise ValueError(
            f"Invalid combination: {model.value} does not belong to {problem.value}. "
            f"Allowed models: {allowed_models}"
        )
    # 2) Model and solver
    if not is_compatible(solver, model):
        allowed_solvers = ", ".join(sorted(s.value for s in solvers_for_model(model)))
        raise ValueError(
            f"Solver {solver.value} does not support model {model.value}. "
            f"Supported solvers: {allowed_solvers or chr(8212)}"
        )
    return True
