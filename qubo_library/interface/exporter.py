import json

import dimod
import numpy as np

from qubo_library.interface.json_serialize import JSONSerializer
from qubo_library.model.cqm_models.cqm_model import CQMModel
from qubo_library.model.mip_models.mip_model import MIPModel
from qubo_library.model.model import Model
from qubo_library.model.problem import Problem
from qubo_library.model.qubo_models.qubo_model import QUBOModel


def export_problem(problem: Problem, path: str, filename: str = None) -> int:
    """
    Exports a Problem to file.

    Parameters
    ----------
    problem: Problem
        A Problem object.
    filename : str
        Name of the file.
    path : str
        Path to the file.

    Returns
    -------
    int
        Hash of the json dictionary.
    """
    print("Exporting Problem...")
    output = dict()

    output.update({"Problem_Name": problem.problem_name.value})
    output.update(
        {
            "Model_Parameters": {
                JSONSerializer.default(key): JSONSerializer.default(
                    problem.problem_parameters[key]
                )
                for key in problem.problem_parameters
            }
        }
    )

    string = json.dumps(output)
    unique_problem_identifier = hash(string)
    output.update({"Unique_Problem_Identifier": unique_problem_identifier})
    if filename is None:
        filename = "Problem_" + str(unique_problem_identifier)
    with open(f"{path}/{filename}.json", "w+") as outfile:
        json.dump(output, outfile, indent=4)

    return unique_problem_identifier


def export_model(
    model: Model, unique_problem_identifier: str, path: str, filename: str | None = None
) -> int:
    """
    Exports a Model Object (QUBO, MIP, CQM)
    Parameters
    ----------
    model : Model

        A Model object.
    unique_problem_identifier : str
        ID of the overlying problem.
    filename : str
        Name of the file.
    path : str
        Path to the file.
    Returns
    -------
    int
        Hash of the json dictionary.
    """

    match model:
        case QUBOModel():
            return export_qubo_model(model, unique_problem_identifier, path, filename)
        case MIPModel():
            return export_mip_model(model, unique_problem_identifier, path, filename)
        case CQMModel():
            return export_cqm_model(model, unique_problem_identifier, path, filename)
        case _:
            raise ValueError(f"Model type {type(model)} not supported for export.")


def export_qubo_model(
    qubo_model: QUBOModel,
    unique_problem_identifier: str,
    path: str,
    filename: str | None = None,
) -> int:
    """
    Exports a QUBOModel Object

    Parameters
    ----------
    qubo_model : QUBOModel
        A QUBOModel object.
    unique_problem_identifier : str
        ID of the overlying problem.
    filename : str
        Name of the file.
    path : str
        Path to the file.

    Returns
    -------
    int
        Hash of the json dictionary.
    """
    print("Exporting Qubo...")
    output = dict()
    output.update({"Model_Type": "QUBO"})
    output.update({"QUBO_Model_Name": qubo_model.qubo_model_name.value})
    bqm, variables = qubo_model.bqm.relabel_variables_as_integers(inplace=False)
    output.update({"QUBO": dimod.serialization.coo.dumps(bqm)})
    output.update({"Variables": JSONSerializer.default(variables)})
    output.update(
        {"Num_Variables": JSONSerializer.default(qubo_model.num_qubo_variables)}
    )
    output.update(
        {"Penalty_Factors": JSONSerializer.default(qubo_model.penalty_factors)}
    )
    output.update({"Unique_Problem_Identifier": unique_problem_identifier})

    string = json.dumps(output)
    unique_qubo_model_identifier = hash(string)
    output.update({"Unique_QUBOModel_Identifier": unique_qubo_model_identifier})

    if filename is None:
        filename = "QUBO_" + str(unique_qubo_model_identifier)

    with open(f"{path}/{filename}.json", "w+") as outfile:
        json.dump(output, outfile, indent=4)

    return unique_qubo_model_identifier


def export_mip_model(
    mip_model: MIPModel,
    unique_problem_identifier: str,
    path: str,
    filename: str | None = None,
) -> int:
    """
    Exports a MIP-Model Object.

    Parameters
    ----------
    mip_model : MIPModel
        A MIPModel object.
    unique_problem_identifier : str
        ID of the overlying problem.
    filename : str
        Name of the file.
    path : str
        Path to the file.

    Returns
    -------
    int
        Hash of the json dictionary.
    """

    print("Exporting MIP...")
    output = dict()
    output.update({"Model_Type": "MIP"})
    output.update({"MIP_Model_Name": mip_model.mip_model_name.value})
    output.update(
        {"Num_Variables": JSONSerializer.default(mip_model.num_mip_variables)}
    )
    output.update({"Unique_Problem_Identifier": unique_problem_identifier})

    string = json.dumps(output)
    unique_mip_model_identifier = hash(string)
    output.update({"Unique_MIPModel_Identifier": unique_mip_model_identifier})

    if filename is None:
        filename = "MIP_" + str(unique_mip_model_identifier)

    with open(f"{path}/{filename}.json", "w+") as outfile:
        json.dump(output, outfile, indent=4)

    return unique_mip_model_identifier


def export_cqm_model(
    cqm_model: CQMModel,
    unique_problem_identifier: str,
    path: str,
    filename: str | None = None,
) -> int:
    """
    Exports a CQMModel Object

    Parameters
    ----------
    cqm_model : CQMModel
        A CQMModel object.
    unique_problem_identifier : str
        ID of the overlying problem.
    filename : str
        Name of the file.
    path : str
        Path to the file.

    Returns
    -------
    int
        Hash of the json dictionary.
    """
    print("Exporting CQM...")
    output = dict()
    output.update({"Model_Type": "CQM"})
    output.update({"CQM_Model_Name": cqm_model.cqm_model_name.value})
    output.update(
        {"Num_Variables": JSONSerializer.default(cqm_model.num_cqm_variables)}
    )
    output.update({"Unique_Problem_Identifier": unique_problem_identifier})

    string = json.dumps(output)
    unique_cqm_model_identifier = hash(string)
    output.update({"Unique_CQMModel_Identifier": unique_cqm_model_identifier})

    if filename is None:
        filename = "CQM_" + str(unique_cqm_model_identifier)

    with open(f"{path}/{filename}.json", "w+") as outfile:
        json.dump(output, outfile, indent=4)

    return unique_cqm_model_identifier


if __name__ == "__main__":
    from qubo_library.model.cqm_models.maximum_independent_set_cqm import (
        MaximumIndependentSetCQMModel,
    )

    # Example MIS CQM
    adjacency_matrix = np.array(
        [
            [0, 1, 1, 0, 0, 0],
            [1, 0, 1, 1, 0, 0],
            [1, 1, 0, 0, 1, 0],
            [0, 1, 0, 0, 1, 1],
            [0, 0, 1, 1, 0, 0],
        ]
    )
    node_weights = [1, 1, 1, 1, 1, 1]
    mis_cqm = MaximumIndependentSetCQMModel(adjacency_matrix, node_weights)

    # export
    export_cqm_model(
        mis_cqm,
        unique_problem_identifier="test_problem",
        path=".",
        filename="test_mis_cqm",
    )
