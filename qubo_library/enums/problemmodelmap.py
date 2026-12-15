from enum import Enum

from qubo_library.enums.modelnames import (
    CQMModelName,
    MIPModelName,
    ModelName,
    QUBOModelName,
)
from qubo_library.enums.problemnames import ProblemName


# Abstraktion: Modellart
class ModelKind(Enum):
    QUBO = "QUBO"
    MIP = "MIP"
    CQM = "CQM"


def model_kind(m: ModelName) -> ModelKind:
    if isinstance(m, QUBOModelName):
        return ModelKind.QUBO
    if isinstance(m, MIPModelName):
        return ModelKind.MIP
    if isinstance(m, CQMModelName):
        return ModelKind.CQM
    raise TypeError(f"Unbekannter Modelltyp: {m!r}")


# Supported models for each problem.
PROBLEM_MODELS: dict[ProblemName, set[ModelName]] = {
    ProblemName.CONTAINERSCHEDULINGPROBLEM: {
        QUBOModelName.CONTAINERSCHEDULINGQUBO,
        MIPModelName.CONTAINERSCHEDULINGMIP,
        CQMModelName.CONTAINERSCHEDULINGCQM,
    },
    ProblemName.VEHICLEROUTINGPROBLEM: {
        QUBOModelName.VEHICLEROUTINGQUBO,
        MIPModelName.VEHICLEROUTINGMIP,
        MIPModelName.VEHICLEROUTINGBINARYMIP,
        CQMModelName.VEHICLEROUTINGCQM,
        CQMModelName.VEHICLEROUTINGBINARYCQM,
    },
    ProblemName.MAXIMUMINDEPENDENTSETPROBLEM: {
        QUBOModelName.MAXIMUMINDEPENDENTSETQUBO,
        MIPModelName.MAXIMUMINDEPENDENTSETMIP,
        CQMModelName.MAXIMUMINDEPENDENTSETCQM,
    },
    ProblemName.MAXIMUMCUTPROBLEM: {
        QUBOModelName.MAXIMUMCUTQUBO,
        MIPModelName.MAXIMUMCUTMIP,
        CQMModelName.MAXIMUMCUTCQM,
    },
    ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM: {
        QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO,
        MIPModelName.PORTFOLIOOPTIMIZATIONMIP,
        CQMModelName.PORTFOLIOOPTIMIZATIONCQM,
    },
    ProblemName.GENERALQUBOPROBLEM: {
        QUBOModelName.GENERALQUBO,
        MIPModelName.GENERALQUBOMIP,
        CQMModelName.GENERALQUBOCQM,
    },
    ProblemName.DUMMYPROBLEM: {
        QUBOModelName.DUMMYQUBO,
        MIPModelName.DUMMYMIP,
        CQMModelName.DUMMYCQM,
    },
}


def is_model_for_problem(problem: ProblemName, model: ModelName) -> bool:
    """Return whether the model belongs to the problem."""
    return model in PROBLEM_MODELS.get(problem, set())


def _allowed_models_str(problem: ProblemName) -> str:
    ms: set[ModelName] = PROBLEM_MODELS.get(problem, set())
    return ", ".join(sorted(m.value for m in ms))


def assert_model_for_problem(problem: ProblemName, model: ModelName) -> None:
    """Raise ValueError if the model does not belong to the problem."""
    if not is_model_for_problem(problem, model):
        raise ValueError(
            f"Model {model.value} does not belong to problem {problem.value}. "
            f"Allowed models: {_allowed_models_str(problem)}"
        )
