import ast
import json
from enum import Enum

import numpy as np

from qubo_library.enums.modelnames import CQMModelName, MIPModelName, QUBOModelName
from qubo_library.enums.parameters import (
    ContainerSchedulingParameter,
    MaximumCutParameter,
    MaximumIndependentSetParameter,
    PortfolioOptimizationParameter,
    VehicleRoutingParameter,
)
from qubo_library.enums.problemmodelmap import ModelKind
from qubo_library.enums.problemnames import ProblemName


class JSONSerializer:
    """Serializer for Dictionaries to JSON."""

    @staticmethod
    def default(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, tuple):
            return str(obj)
        if isinstance(obj, dict):
            return {str(key): obj[key] for key in obj}
        return obj


class JSONDeserializer:

    def _deserialize_parameter_dictionary(
        self, problemName: ProblemName, parameters: dict
    ) -> None:
        """
        Deserialize the parameter dictionary individually for each model.

        Parameters
        ----------
        modelname : ProblemName
            Enum name of the model.
        parameters : dict
            parameter dictionary.
        """

        assert (
            problemName in ProblemName
        ), f"The Problem Name {problemName} is not known."

        match problemName:
            case ProblemName.CONTAINERSCHEDULINGPROBLEM:
                for param in ContainerSchedulingParameter:
                    assert (
                        param.value in parameters
                    ), f"Malformed Parameter Dictionary, Parameter {param.value} missing."
                return parameters
            case ProblemName.MAXIMUMINDEPENDENTSETPROBLEM:
                for param in MaximumIndependentSetParameter:
                    if (
                        param.value != MaximumIndependentSetParameter.NODEWEIGHTS.value
                    ):  # Optional
                        assert (
                            param.value in parameters
                        ), f"Malformed Parameter Dictionary, Parameter {param.value} missing."
                parameters[MaximumIndependentSetParameter.ADJACENCYMATRIX.value] = (
                    np.array(
                        parameters[MaximumIndependentSetParameter.ADJACENCYMATRIX.value]
                    )
                )
            case ProblemName.MAXIMUMCUTPROBLEM:
                for param in MaximumCutParameter:
                    assert (
                        param.value in parameters
                    ), f"Malformed Parameter Dictionary, Parameter {param.value} missing."
                parameters[MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value] = (
                    np.array(
                        parameters[MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value]
                    )
                )
            case ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM:
                for param in PortfolioOptimizationParameter:
                    assert (
                        param.value in parameters
                    ), f"Malformed Parameter Dictionary, Parameter {param.value} missing."
                weights_values = parameters[
                    PortfolioOptimizationParameter.WEIGHTSVALUES.value
                ]
                parameters[PortfolioOptimizationParameter.WEIGHTSVALUES.value] = {
                    int(key): {
                        int(subkey): weights_values[key][subkey]
                        for subkey in weights_values[key]
                    }
                    for key in weights_values
                }
                leistungsabschlag = parameters[
                    PortfolioOptimizationParameter.LEISTUNGSABSCHLAG.value
                ]
                parameters[PortfolioOptimizationParameter.LEISTUNGSABSCHLAG.value] = {
                    tuple(ast.literal_eval(key)): leistungsabschlag[key]
                    for key in leistungsabschlag
                }
            case ProblemName.VEHICLEROUTINGPROBLEM:
                for param in VehicleRoutingParameter:
                    assert (
                        param.value in parameters
                    ), f"Malformed Parameter Dictionary, Parameter {param.value} missing."
                parameters[VehicleRoutingParameter.DISTANCEMATRIX.value] = np.array(
                    parameters[VehicleRoutingParameter.DISTANCEMATRIX.value]
                )

    def deserialize_problem_file(self, data: dict):
        """
        Deserialize a Model File.

        Parameters
        ----------
        data : dict
            Dictionary of a Model JSON
        """

        assert (
            "Problem_Name" in data
        ), "Json data malformed, Problem_Name not contained in loaded json file."
        data["Problem_Name"] = ProblemName(data["Problem_Name"])
        assert (
            "Model_Parameters" in data
        ), "Json data malformed, Model_Parameters not contained in loaded json file."
        assert (
            "Unique_Problem_Identifier" in data
        ), "Json data malformed, Unique_Problem_Identifier not contained in loaded json file."
        self._deserialize_parameter_dictionary(
            problemName=data["Problem_Name"], parameters=data["Model_Parameters"]
        )

    def deserialize_qubo_file(self, data: dict):
        """
        Deserialize a QUBO File.

        Parameters
        ----------
        data : dict
            Dictionary of a QUBO JSON
        """

        assert (
            "QUBO_Model_Name" in data
        ), "Json data malformed, QUBO_Model_Name not contained in loaded json file."
        data["QUBO_Model_Name"] = QUBOModelName(data["QUBO_Model_Name"])
        assert (
            "QUBO" in data
        ), "Json data malformed, QUBO not contained in loaded json file."
        assert (
            "Variables" in data
        ), "Json data malformed, Variables not contained in loaded json file."
        assert (
            "Num_Variables" in data
        ), "Json data malformed, Num_Variables not contained in loaded json file."
        assert (
            "Penalty_Factors" in data
        ), "Json data malformed, Penalty_Factors not contained in loaded json file."
        assert (
            "Unique_Problem_Identifier" in data
        ), "Json data malformed, Unique_Problem_Identifier not contained in loaded json file."
        assert (
            "Unique_QUBOModel_Identifier" in data
        ), "Json data malformed, Unique_QUBOModel_Identifier not contained in loaded json file."

    def deserialize_mip_file(self, data: dict):
        """
        Deserialize a MIP File.

        Parameters
        ----------
        data : dict
            Dictionary of a MIP JSON
        """

        assert (
            "MIP_Model_Name" in data
        ), "Json data malformed, MIP_Model_Name not contained in loaded json file."
        data["MIP_Model_Name"] = MIPModelName(data["MIP_Model_Name"])
        assert (
            "Num_Variables" in data
        ), "Json data malformed, Num_Variables not contained in loaded json file."
        assert (
            "Unique_Problem_Identifier" in data
        ), "Json data malformed, Unique_Problem_Identifier not contained in loaded json file."
        assert (
            "Unique_MIPModel_Identifier" in data
        ), "Json data malformed, Unique_MIPModel_Identifier not contained in loaded json file."

    def deserialize_cqm_file(self, data: dict):
        """
        TODO implement CQM deserialization functionality
        """
        assert (
            "CQM_Model_Name" in data
        ), "Json data malformed, CQM_Model_Name not contained in loaded json file."
        data["CQM_Model_Name"] = CQMModelName(data["CQM_Model_Name"])
        assert (
            "Num_Variables" in data
        ), "Json data malformed, Num_Variables not contained in loaded json file."
        assert (
            "Unique_Problem_Identifier" in data
        ), "Json data malformed, Unique_Problem_Identifier not contained in loaded json file."
        assert (
            "Unique_CQMModel_Identifier" in data
        ), "Json data malformed, Unique_CQMModel_Identifier not contained in loaded json file."


def load_qubo_model_json(filename: str, path: str) -> dict:
    """
    Load a qubo model file.

    Parameters
    ----------
    filename : str
        Name of the file.
    path : str
        Path to the file.
    with_qubo : bool, optional
        Save the QUBO matrix in coo fashion as well, by default True

    Returns
    -------
    dict
        Dictionary with JSON data.
    """

    with open(f"{path}/{filename}.json", "r") as file:
        data = json.load(file)
    JSONDeserializer().deserialize_qubo_file(data)
    return data


def load_mip_model_json(filename: str, path: str) -> dict:
    """
    Load a MIP model file.

    Parameters
    ----------
    filename : str
        Name of the file.
    path : str
        Path to the file.

    Returns
    -------
    dict
        Dictionary with JSON data.
    """

    with open(f"{path}/{filename}.json", "r") as file:
        data = json.load(file)

    JSONDeserializer().deserialize_mip_file(data)
    return data


def load_cqm_model_json(filename: str, path: str) -> dict:
    """
    TODO implement CQM loading functionality

    Parameters
    ----------
    filename : str
        Name of the file.
    path : str
        Path to the file.

    Returns
    -------
    dict
        Dictionary with JSON data.
    """
    with open(f"{path}/{filename}.json", "r") as file:
        data = json.load(file)

    JSONDeserializer().deserialize_cqm_file(data)
    return data


def load_model_json(filename: str, path: str) -> dict:
    """
    Load a model file.

    Parameters
    ----------
    filename : str
        Name of the file.
    path : str
        Path to the file.

    Returns
    -------
    dict
        Dictionary with JSON data.
    """

    with open(f"{path}/{filename}.json", "r") as file:
        data = json.load(file)

    if "MIP_Model_Name" in data:
        JSONDeserializer().deserialize_mip_file(data)
        model_kind = ModelKind.MIP
    elif "CQM_Model_Name" in data:
        JSONDeserializer().deserialize_cqm_file(data)
        model_kind = ModelKind.CQM
    elif "QUBO_Model_Name" in data:
        JSONDeserializer().deserialize_qubo_file(data)
        model_kind = ModelKind.QUBO
    return data, model_kind


def load_problem_json(filename: str, path: str) -> dict:
    """
    Load a problem file.

    Parameters
    ----------
    filename : str
        Name of the file.
    path : str
        Path to the file.

    Returns
    -------
    dict
        Dictionary with JSON data.
    """

    with open(f"{path}/{filename}.json", "r") as file:
        data = json.load(file)

    JSONDeserializer().deserialize_problem_file(data)
    return data
