import json

import numpy as np
from qubo_library.build.cqm_builder import build_cqm_model
from qubo_library.build.mip_builder import build_mip_model
from qubo_library.build.qubo_builder import build_qubo_model
from qubo_library.interface.json_serialize import load_cqm_model_json, load_mip_model_json, load_model_json, load_problem_json, load_qubo_model_json
from qubo_library.model.cqm_models.cqm_model import CQMModel
from qubo_library.model.mip_models.mip_model import MIPModel

from qubo_library.model.model import Model
from qubo_library.model.qubo_models.qubo_model import QUBOModel
from qubo_library.enums.modelsolvermap import ModelKind


def import_model(problem_path: str, problem_filename: str, model_path: str, model_filename: str) -> Model:
    """ 
    Generic importer for models.

    Parameters
    ----------
    problem_path : str
        Path to the problem file.
    problem_filename : str
        Filename of the problem file.
    model_path : str
        Path of the model file.
    model_filename : str
        Filename of the model file.
    Returns
    -------
    Model
        The Model object saved in the files.
    """

    problem_data = load_problem_json(filename=problem_filename, path=problem_path)
    model_data, model_kind = load_model_json(filename=model_filename, path=model_path)
    assert problem_data["Unique_Problem_Identifier"] == model_data["Unique_Problem_Identifier"], "IDs do not match: Problem ID " + str(problem_data["Unique_Problem_Identifier"]) + " vs. Model Problem ID " + str(model_data["Unique_Problem_Identifier"])

    if model_kind == ModelKind.QUBO:
        model = import_qubo(problem_path=problem_path,
                                problem_filename=problem_filename,
                                qubo_path=model_path,
                                qubo_filename=model_filename)
    elif model_kind == ModelKind.CQM:
        model = import_cqm(problem_path=problem_path,
                           problem_filename=problem_filename,
                           cqm_path=model_path,
                           cqm_filename=model_filename)  
    elif model_kind == ModelKind.MIP:
        model = import_mip(problem_path=problem_path,
                            problem_filename=problem_filename,
                            mip_path=model_path,
                            mip_filename=model_filename)

    return model

def import_qubo(problem_path: str, problem_filename: str, qubo_path: str, qubo_filename: str) -> QUBOModel:
    """ 
    Importer for qubo models.

    Parameters
    ----------
    problem_path : str
        Path to the problem file.
    problem_filename : str
        Filename of the problem file.
    qubo_path : str
        Path of the qubo model file.
    qubo_filename : str
        Filename of the qubo model file.

    Returns
    -------
    QUBOModel
        The QUBOModel object saved in the files.
    """   

    problem_data = load_problem_json(filename=problem_filename, path=problem_path)
    qubo_data = load_qubo_model_json(filename=qubo_filename, path=qubo_path)
    assert problem_data["Unique_Problem_Identifier"] == qubo_data["Unique_Problem_Identifier"], "IDs do not match: Problem ID " + str(problem_data["Unique_Problem_Identifier"]) + " vs. QUBO Model Problem ID " + str(qubo_data["Unique_Problem_Identifier"])
    
    model = build_qubo_model(problem_name=problem_data["Problem_Name"],
                             qubo_model_name=qubo_data["QUBO_Model_Name"], 
                             model_parameters=problem_data["Model_Parameters"], 
                             penalty_factors=qubo_data["Penalty_Factors"],
                             problem_instance_id=problem_data["Unique_Problem_Identifier"],
                             model_instance_id=qubo_data["Unique_QUBOModel_Identifier"])  
    return model


def import_mip(problem_path: str, problem_filename: str, mip_path: str, mip_filename: str) -> MIPModel:
    """ 
    Importer for mip models.

    Parameters
    ----------
    problem_path : str
        Path to the problem file.
    problem_filename : str
        Filename of the problem file.
    mip_path : str
        Path of the mip model file.
    mip_filename : str
        Filename of the mip model file.

    Returns
    -------
    MIPModel
        The MIPModel object saved in the files.
    """    
     
    problem_data = load_problem_json(filename=problem_filename, path=problem_path)
    mip_data = load_mip_model_json(filename=mip_filename, path=mip_path)
    assert problem_data["Unique_Problem_Identifier"] == mip_data["Unique_Problem_Identifier"], "IDs do not match: Problem ID " + str(problem_data["Unique_Problem_Identifier"]) + " vs. MIP Model Problem ID " + str(mip_data["Unique_Problem_Identifier"])
    
    model = build_mip_model(problem_name=problem_data["Problem_Name"],
                            mip_model_name=mip_data["MIP_Model_Name"], 
                            model_parameters=problem_data["Model_Parameters"],
                             problem_instance_id=problem_data["Unique_Problem_Identifier"],
                             model_instance_id=mip_data["Unique_MIPModel_Identifier"])  
    return model

def import_cqm(problem_path: str, problem_filename: str, cqm_path: str, cqm_filename: str) -> CQMModel:
    """ 
    Importer for cqm models.

    Parameters
    ----------
    problem_path : str
        Path to the problem file.
    problem_filename : str
        Filename of the problem file.
    mip_path : str
        Path of the cqm model file.
    cqm_filename : str
        Filename of the cqm model file.

    Returns
    -------
    CQMModel
        The CQMModel object saved in the files.
    """    
     
    problem_data = load_problem_json(filename=problem_filename, path=problem_path)
    cqm_data = load_cqm_model_json(filename=cqm_filename, path=cqm_path)
    assert problem_data["Unique_Problem_Identifier"] == cqm_data["Unique_Problem_Identifier"], "IDs do not match."

    model = build_cqm_model(problem_name=problem_data["Problem_Name"],
                            cqm_model_name=cqm_data["CQM_Model_Name"], 
                            model_parameters=problem_data["Model_Parameters"],
                             problem_instance_id=problem_data["Unique_Problem_Identifier"],
                             model_instance_id=cqm_data["Unique_CQMModel_Identifier"])  
    return model

