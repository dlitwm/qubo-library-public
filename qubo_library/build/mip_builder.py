from qubo_library.enums.modelnames import MIPModelName
from qubo_library.enums.parameters import (
    ContainerSchedulingParameter,
    DummyParameter,
    GeneralQUBOParameter,
    MaximumCutParameter,
    MaximumIndependentSetParameter,
    PortfolioOptimizationParameter,
    VehicleRoutingParameter,
)
from qubo_library.enums.problemnames import ProblemName
from qubo_library.model.mip_models.container_scheduling_mip import (
    ContainerSchedulingMIPModel,
)
from qubo_library.model.mip_models.dummy_mip import DummyMIPModel
from qubo_library.model.mip_models.general_qubo_mip import GeneralQUBOMIPModel
from qubo_library.model.mip_models.maximum_cut_mip import MaximumCutMIPModel
from qubo_library.model.mip_models.maximum_independent_set_mip import (
    MaximumIndependentSetMIPModel,
)
from qubo_library.model.mip_models.mip_model import MIPModel
from qubo_library.model.mip_models.portfolio_optimization_mip import (
    PortfolioOptimizationMIPModel,
)
from qubo_library.model.mip_models.vehicle_routing_binary_mip import (
    VehicleRoutingBinaryMIPModel,
)
from qubo_library.model.mip_models.vehicle_routing_mip import VehicleRoutingMIPModel


def build_mip_model(
    problem_name: ProblemName,
    mip_model_name: MIPModelName,
    model_parameters: dict,
    problem_instance_id: str = None,
    model_instance_id: str = None,
    **kwargs,
) -> MIPModel:
    """Builder for the MIPModel object.

    Parameters
    ----------
    problem_name : ProblemName
        ProblemName of the problem, see Enum enum/modelnames/ProblemName.
    mip_model_name : MIPModelName
        MIPModelName of the problem, see Enum enum/modelnames/MIPModelName.
    model_parameters : dict
        Parameter dictionary of the problem.
    problem_instance_id : str, optional
        Problem Instance ID, by default None
    model_instance_id : str, optional
        Model Instance ID, by default None

    Returns
    -------
    MIPModel
        A MIPModel object, that stores all data and the (GUROBI) model itself.

    Raises
    ------
    ValueError
        No valid mip_model_name.
    """

    match mip_model_name:

        case MIPModelName.CONTAINERSCHEDULINGMIP:
            assert (
                problem_name == ProblemName.CONTAINERSCHEDULINGPROBLEM
            ), f"ProblemName ({problem_name}) and MipModelName ({mip_model_name}) don't match."
            for member in ContainerSchedulingParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {MIPModelName.CONTAINERSCHEDULINGMIP}"
            model = ContainerSchedulingMIPModel(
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

        case MIPModelName.MAXIMUMINDEPENDENTSETMIP:
            assert (
                problem_name == ProblemName.MAXIMUMINDEPENDENTSETPROBLEM
            ), f"ProblemName ({problem_name}) and MipModelName ({mip_model_name}) don't match."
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
                ), f"{member.value} not contained in model_parameters of {MIPModelName.MAXIMUMINDEPENDENTSETMIP.value}"
            model = MaximumIndependentSetMIPModel(
                adjacency_matrix=model_parameters[
                    MaximumIndependentSetParameter.ADJACENCYMATRIX.value
                ],
                node_weights=model_parameters[
                    MaximumIndependentSetParameter.NODEWEIGHTS.value
                ],
                problem_instance_id=problem_instance_id,
                model_instance_id=model_instance_id,
            )

        case MIPModelName.MAXIMUMCUTMIP:
            assert (
                problem_name == ProblemName.MAXIMUMCUTPROBLEM
            ), f"ProblemName ({problem_name}) and MipModelName ({mip_model_name}) don't match."
            for member in MaximumCutParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {MIPModelName.MAXIMUMCUTMIP}"
            model = MaximumCutMIPModel(
                weighted_adjacency_matrix=model_parameters[
                    MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value
                ],
                problem_instance_id=problem_instance_id,
                model_instance_id=model_instance_id,
            )

        case MIPModelName.VEHICLEROUTINGMIP:
            assert (
                problem_name == ProblemName.VEHICLEROUTINGPROBLEM
            ), f"ProblemName ({problem_name}) and MipModelName ({mip_model_name}) don't match."
            for member in VehicleRoutingParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {MIPModelName.VEHICLEROUTINGMIP}"
            model = VehicleRoutingMIPModel(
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

        case MIPModelName.VEHICLEROUTINGBINARYMIP:
            assert (
                problem_name == ProblemName.VEHICLEROUTINGPROBLEM
            ), f"ProblemName ({problem_name}) and MipModelName ({mip_model_name}) don't match."
            for member in VehicleRoutingParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {MIPModelName.VEHICLEROUTINGMIP}"
            model = VehicleRoutingBinaryMIPModel(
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

        case MIPModelName.PORTFOLIOOPTIMIZATIONMIP:
            assert (
                problem_name == ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM
            ), f"ProblemName ({problem_name.value}) and MipModelName ({mip_model_name}) don't match."
            for member in PortfolioOptimizationParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {MIPModelName.PORTFOLIOOPTIMIZATIONMIP}"
            model = PortfolioOptimizationMIPModel(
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
        case MIPModelName.GENERALQUBOMIP:
            assert (
                problem_name == ProblemName.GENERALQUBOPROBLEM
            ), f"ProblemName ({problem_name}) and MipModelName ({mip_model_name}) don't match."
            for member in GeneralQUBOParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {MIPModelName.GENERALQUBOMIP}"
            model = GeneralQUBOMIPModel(
                qubo_matrix=model_parameters[GeneralQUBOParameter.QUBOMATRIX.value],
                problem_instance_id=problem_instance_id,
                model_instance_id=model_instance_id,
            )
        case MIPModelName.DUMMYMIP:
            assert (
                problem_name == ProblemName.DUMMYPROBLEM
            ), f"ProblemName ({problem_name}) and MipModelName ({mip_model_name}) don't match."
            for member in DummyParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {MIPModelName.DUMMYMIP}"
            model = DummyMIPModel(
                dummy_parameter_0=model_parameters[
                    DummyParameter.DUMMYPARAMETER0.value
                ],
                dummy_parameter_1=model_parameters[
                    DummyParameter.DUMMYPARAMETER1.value
                ],
                problem_instance_id=problem_instance_id,
                model_instance_id=model_instance_id,
            )
        case _:
            raise ValueError(f"{mip_model_name} is not a valid MipModel Name.")

    return model
