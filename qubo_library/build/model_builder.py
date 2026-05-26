from typing import Sequence

from qubo_library.enums.modelnames import ModelName
from qubo_library.model.model import Model
from qubo_library.enums.problemnames import ProblemName

from qubo_library.enums.modelsolvermap import model_kind, ModelKind

from qubo_library.build.cqm_builder import build_cqm_model
from qubo_library.build.mip_builder import build_mip_model
from qubo_library.build.qubo_builder import build_qubo_model


def build_model(problem_name: ProblemName, model_name: ModelName, model_parameters: dict, 
                     problem_instance_id: str=None, model_instance_id: str=None, **kwargs) -> Model:
    if model_kind(model_name) == ModelKind.QUBO:
        return build_qubo_model(problem_name=problem_name, 
                                qubo_model_name=model_name, 
                                model_parameters=model_parameters, 
                                problem_instance_id=problem_instance_id,
                                model_instance_id=model_instance_id,
                                penalty_factors=kwargs.get("penalty_factors", None))
    elif model_kind(model_name) == ModelKind.CQM:
        return build_cqm_model(problem_name=problem_name, 
                               cqm_model_name=model_name, 
                              model_parameters=model_parameters, 
                              problem_instance_id=problem_instance_id,
                              model_instance_id=model_instance_id)
    elif model_kind(model_name) == ModelKind.MIP:
        return build_mip_model(problem_name=problem_name,
                               mip_model_name=model_name, 
                               model_parameters=model_parameters, 
                               problem_instance_id=problem_instance_id,
                               model_instance_id=model_instance_id)
    