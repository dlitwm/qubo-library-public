from qubo_library.enums.modelnames import CQMModelName
from qubo_library.enums.parameters import (
    ContainerSchedulingParameter,
    MaximumCutParameter,
    MaximumIndependentSetParameter,
    PortfolioOptimizationParameter,
    VehicleRoutingParameter,
)
from qubo_library.enums.problemnames import ProblemName
from qubo_library.model.cqm_models.container_scheduling_cqm import (
    ContainerSchedulingCQMModel,
)
from qubo_library.model.cqm_models.cqm_model import CQMModel
from qubo_library.model.cqm_models.maximum_cut_cqm import MaximumCutCQMModel
from qubo_library.model.cqm_models.maximum_independent_set_cqm import (
    MaximumIndependentSetCQMModel,
)
from qubo_library.model.cqm_models.portfolio_optimization_cqm import (
    PortfolioOptimizationCQMModel,
)
from qubo_library.model.cqm_models.vehicle_routing_binary_cqm import (
    VehicleRoutingBinaryCQMModel,
)
from qubo_library.model.cqm_models.vehicle_routing_cqm import VehicleRoutingCQMModel


def build_cqm_model(
    problem_name: ProblemName,
    cqm_model_name: CQMModelName,
    model_parameters: dict,
    problem_instance_id: str = None,
    model_instance_id: str = None,
) -> CQMModel:
    """Builder for the CQMModel object.
    Parameters
    ----------
    problem_name : ProblemName
        ProblemName of the problem, see Enum enum/modelnames/ProblemName.
    cqm_model_name : CQMModelName
        CQMModelName of the problem, see Enum enum/modelnames/CQMModelName.
    model_parameters : dict
        Parameter dictionary of the problem.
    problem_instance_id : str, optional
        Problem Instance ID, by default None
    model_instance_id : str, optional
        Model Instance ID, by default None

    Returns
    -------
    CQMModel
        The constructed CQMModel object.
    Raises
    ------
    ValueError
        If the problem or model name is unknown.
    """

    match cqm_model_name:

        case CQMModelName.CONTAINERSCHEDULINGCQM:
            assert (
                problem_name == ProblemName.CONTAINERSCHEDULINGPROBLEM
            ), f"ProblemName ({problem_name}) and CQMModelName ({cqm_model_name}) don't match."
            for member in ContainerSchedulingParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {CQMModelName.CONTAINERSCHEDULINGCQM}"
            model = ContainerSchedulingCQMModel(
                num_bays=model_parameters[ContainerSchedulingParameter.NUMBAYS.value],
                T=model_parameters[ContainerSchedulingParameter.T.value],
                container_data=model_parameters[
                    ContainerSchedulingParameter.CONTAINERDATA.value
                ],
                bay_groups=model_parameters[
                    ContainerSchedulingParameter.BAYGROUPS.value
                ],
                problem_instance_id=problem_instance_id,
                model_instance_id=model_instance_id,
            )

        case CQMModelName.MAXIMUMINDEPENDENTSETCQM:
            assert (
                problem_name == ProblemName.MAXIMUMINDEPENDENTSETPROBLEM
            ), f"ProblemName ({problem_name}) and CQMModelName ({cqm_model_name}) don't match."
            if MaximumIndependentSetParameter.NODEWEIGHTS.value not in model_parameters:
                model_parameters[MaximumIndependentSetParameter.NODEWEIGHTS.value] = [
                    1
                    for _ in range(
                        len(
                            model_parameters[
                                MaximumIndependentSetParameter.ADJACENCYMATRIX.value
                            ]
                        )
                    )
                ]
            for member in MaximumIndependentSetParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {CQMModelName.MAXIMUMINDEPENDENTSETCQM}"
            model = MaximumIndependentSetCQMModel(
                adjacency_matrix=model_parameters[
                    MaximumIndependentSetParameter.ADJACENCYMATRIX.value
                ],
                node_weights=model_parameters[
                    MaximumIndependentSetParameter.NODEWEIGHTS.value
                ],
                problem_instance_id=problem_instance_id,
                model_instance_id=model_instance_id,
            )
        case CQMModelName.MAXIMUMCUTCQM:
            assert (
                problem_name == ProblemName.MAXIMUMCUTPROBLEM
            ), f"ProblemName ({problem_name}) and CQMModelName ({cqm_model_name}) don't match."
            for member in MaximumCutParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {CQMModelName.MAXIMUMCUTCQM}"
            model = MaximumCutCQMModel(
                weighted_adjacency_matrix=model_parameters[
                    MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value
                ],
                problem_instance_id=problem_instance_id,
                model_instance_id=model_instance_id,
            )
        case CQMModelName.PORTFOLIOOPTIMIZATIONCQM:
            assert (
                problem_name == ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM
            ), f"ProblemName ({problem_name}) and CQMModelName ({cqm_model_name}) don't match."
            for member in PortfolioOptimizationParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {CQMModelName.PORTFOLIOOPTIMIZATIONCQM}"
            model = PortfolioOptimizationCQMModel(
                weights_values=model_parameters[
                    PortfolioOptimizationParameter.WEIGHTSVALUES.value
                ],
                budget=model_parameters[PortfolioOptimizationParameter.BUDGET.value],
                verbund=model_parameters[PortfolioOptimizationParameter.VERBUND.value],
                leistungsabschlag=model_parameters[
                    PortfolioOptimizationParameter.LEISTUNGSABSCHLAG.value
                ],
                problem_instance_id=problem_instance_id,
                model_instance_id=model_instance_id,
            )
        case CQMModelName.VEHICLEROUTINGCQM:
            assert (
                problem_name == ProblemName.VEHICLEROUTINGPROBLEM
            ), f"ProblemName ({problem_name}) and CQMModelName ({cqm_model_name}) don't match."
            for member in VehicleRoutingParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {CQMModelName.VEHICLEROUTINGCQM}"
            model = VehicleRoutingCQMModel(
                distance_matrix=model_parameters[
                    VehicleRoutingParameter.DISTANCEMATRIX.value
                ],
                num_vehicles=model_parameters[
                    VehicleRoutingParameter.NUMVEHICLES.value
                ],
                vehicle_capacity=model_parameters[
                    VehicleRoutingParameter.VEHICLECAPACITY.value
                ],
                problem_instance_id=problem_instance_id,
                model_instance_id=model_instance_id,
            )
        case CQMModelName.VEHICLEROUTINGBINARYCQM:
            assert (
                problem_name == ProblemName.VEHICLEROUTINGPROBLEM
            ), f"ProblemName ({problem_name}) and CQMModelName ({cqm_model_name}) don't match."
            for member in VehicleRoutingParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {CQMModelName.VEHICLEROUTINGCQM}"
            model = VehicleRoutingBinaryCQMModel(
                distance_matrix=model_parameters[
                    VehicleRoutingParameter.DISTANCEMATRIX.value
                ],
                num_vehicles=model_parameters[
                    VehicleRoutingParameter.NUMVEHICLES.value
                ],
                vehicle_capacity=model_parameters[
                    VehicleRoutingParameter.VEHICLECAPACITY.value
                ],
                problem_instance_id=problem_instance_id,
                model_instance_id=model_instance_id,
            )
        case _:
            raise ValueError(f"No valid cqm_model_name ({cqm_model_name}).")

    return model
