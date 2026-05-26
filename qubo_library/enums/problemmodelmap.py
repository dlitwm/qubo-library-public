from enum import Enum
from typing import Union, Set

from qubo_library.enums.modelnames import CQMModelName
from qubo_library.enums.modelnames import MIPModelName
from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.enums.modelnames import ModelName
from qubo_library.enums.problemnames import ProblemName

# Abstraktion: Modellart
class ModelKind(Enum):
    QUBO = "QUBO"
    MIP  = "MIP"
    CQM  = "CQM"

def model_kind(m: ModelName) -> ModelKind:
    if isinstance(m, QUBOModelName): return ModelKind.QUBO
    if isinstance(m, MIPModelName):  return ModelKind.MIP
    if isinstance(m, CQMModelName):  return ModelKind.CQM
    raise TypeError(f"Unbekannter Modelltyp: {m!r}")

# 1) Welche Modelle gehören zu welchem Problem?
PROBLEM_MODELS: dict[ProblemName, Set[ModelName]] = {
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
    """True, wenn das Modell zu diesem Problem gehört."""
    return model in PROBLEM_MODELS.get(problem, set())

def _allowed_models_str(problem: ProblemName) -> str:
    ms: Set[ModelName] = PROBLEM_MODELS.get(problem, set())
    return ", ".join(sorted(m.value for m in ms))

def assert_model_for_problem(problem: ProblemName, model: ModelName) -> None:
    """Wirft ValueError mit klarer Meldung, falls Modell nicht zum Problem passt."""
    if not is_model_for_problem(problem, model):
        raise ValueError(
            f"Modell {model.value} gehört nicht zum Problem {problem.value}. "
            f"Erlaubte Modelle: {_allowed_models_str(problem)}"
        )
