from collections.abc import Sequence

from qubo_library.enums.modelnames import QUBOModelName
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
from qubo_library.model.qubo_models.container_scheduling_qubo import (
    ContainerSchedulingQUBOModel,
)
from qubo_library.model.qubo_models.dummy_qubo import DummyQUBOModel
from qubo_library.model.qubo_models.general_qubo_qubo import GeneralQUBOQUBOModel
from qubo_library.model.qubo_models.maximum_cut_qubo import MaximumCutQUBOModel
from qubo_library.model.qubo_models.maximum_independent_set_qubo import (
    MaximumIndependentSetQUBOModel,
)
from qubo_library.model.qubo_models.portfolio_optimization_qubo import (
    PortfolioQUBOModel,
)
from qubo_library.model.qubo_models.qubo_model import QUBOModel
from qubo_library.model.qubo_models.vehicle_routing_qubo import VehicleRoutingQUBOModel


def build_qubo_model(
    problem_name: ProblemName,
    qubo_model_name: QUBOModelName,
    model_parameters: dict,
    penalty_factors: Sequence | None = None,
    problem_instance_id: str = None,
    model_instance_id: str = None,
) -> QUBOModel:
    """Builder for the QUBOModel object.

    Parameters
    ----------
    problem_name : ProblemName
        ProblemName of the problem, see Enum enum/modelnames/ProblemName.
    qubo_model_name : QUBOModelName
        QUBOModelName of the problem, see Enum enum/modelnames/QUBOModelName.
    model_parameters : dict
        Parameter dictionary of the problem.
    penalty_factors : Sequence
        The penalty factors, which is a sequence of floats with length equal to the number of penalty terms.
    problem_instance_id : str, optional
        Problem Instance ID, by default None
    model_instance_id : str, optional
        Model Instance ID, by default None

    Returns
    -------
    QUBOModel
        A QUBOModel object, that stores all data and the (pyqubo) model itself.

    Raises
    ------
    ValueError
        No valid qubo_model_name.
    """

    match qubo_model_name:
        case QUBOModelName.CONTAINERSCHEDULINGQUBO:
            assert (
                problem_name == ProblemName.CONTAINERSCHEDULINGPROBLEM
            ), f"ProblemName ({problem_name}) and QuboModelName ({qubo_model_name}) don't match."
            for member in ContainerSchedulingParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {QUBOModelName.CONTAINERSCHEDULINGQUBO}"
            model = ContainerSchedulingQUBOModel(
                num_bays=model_parameters[ContainerSchedulingParameter.NUMBAYS.value],
                T=model_parameters[ContainerSchedulingParameter.T.value],
                container_data=model_parameters[
                    ContainerSchedulingParameter.CONTAINERDATA.value
                ],
                bay_groups=model_parameters[
                    ContainerSchedulingParameter.BAYGROUPS.value
                ],
                penalty_factors=penalty_factors,
                problem_instance_id=problem_instance_id,
                model_instance_id=model_instance_id,
            )

        case QUBOModelName.MAXIMUMINDEPENDENTSETQUBO:
            assert (
                problem_name == ProblemName.MAXIMUMINDEPENDENTSETPROBLEM
            ), f"ProblemName ({problem_name}) and QuboModelName ({qubo_model_name}) don't match."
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
                ), f"{member.value} not contained in model_parameters of {QUBOModelName.MAXIMUMINDEPENDENTSETQUBO}"
            model = MaximumIndependentSetQUBOModel(
                adjacency_matrix=model_parameters[
                    MaximumIndependentSetParameter.ADJACENCYMATRIX.value
                ],
                node_weights=model_parameters[
                    MaximumIndependentSetParameter.NODEWEIGHTS.value
                ],
                penalty_factors=penalty_factors,
                problem_instance_id=problem_instance_id,
                model_instance_id=model_instance_id,
            )

        case QUBOModelName.MAXIMUMCUTQUBO:
            assert (
                problem_name == ProblemName.MAXIMUMCUTPROBLEM
            ), f"ProblemName ({problem_name}) and QuboModelName ({qubo_model_name}) don't match."
            for member in MaximumCutParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {QUBOModelName.MAXIMUMCUTQUBO}"
            model = MaximumCutQUBOModel(
                weighted_adjacency_matrix=model_parameters[
                    MaximumCutParameter.WEIGHTEDADJACENCYMATRIX.value
                ],
                penalty_factors=penalty_factors,
                problem_instance_id=problem_instance_id,
                model_instance_id=model_instance_id,
            )

        case QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO:
            assert (
                problem_name == ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM
            ), f"ProblemName ({problem_name}) and QuboModelName ({qubo_model_name}) don't match."
            for member in PortfolioOptimizationParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO}"
            model = PortfolioQUBOModel(
                weights_values=model_parameters[
                    PortfolioOptimizationParameter.WEIGHTSVALUES.value
                ],
                budget=model_parameters[PortfolioOptimizationParameter.BUDGET.value],
                verbund=model_parameters[PortfolioOptimizationParameter.VERBUND.value],
                leistungsabschlag=model_parameters[
                    PortfolioOptimizationParameter.LEISTUNGSABSCHLAG.value
                ],
                penalty_factors=penalty_factors,
                problem_instance_id=problem_instance_id,
                model_instance_id=model_instance_id,
            )

        case QUBOModelName.VEHICLEROUTINGQUBO:
            assert (
                problem_name == ProblemName.VEHICLEROUTINGPROBLEM
            ), f"ProblemName ({problem_name}) and QuboModelName ({qubo_model_name}) don't match."
            for member in VehicleRoutingParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {QUBOModelName.VEHICLEROUTINGQUBO}"
            model = VehicleRoutingQUBOModel(
                distance_matrix=model_parameters[
                    VehicleRoutingParameter.DISTANCEMATRIX.value
                ],
                num_vehicles=model_parameters[
                    VehicleRoutingParameter.NUMVEHICLES.value
                ],
                vehicle_capacity=model_parameters[
                    VehicleRoutingParameter.VEHICLECAPACITY.value
                ],
                penalty_factors=penalty_factors,
                problem_instance_id=problem_instance_id,
                model_instance_id=model_instance_id,
            )

        case QUBOModelName.GENERALQUBO:
            assert (
                problem_name == ProblemName.GENERALQUBOPROBLEM
            ), f"ProblemName ({problem_name}) and QuboModelName ({qubo_model_name}) don't match."
            for member in GeneralQUBOParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {QUBOModelName.GENERALQUBO}"
            model = GeneralQUBOQUBOModel(
                qubo_matrix=model_parameters[GeneralQUBOParameter.QUBOMATRIX.value],
                penalty_factors=penalty_factors,
                problem_instance_id=problem_instance_id,
                model_instance_id=model_instance_id,
            )
        case QUBOModelName.DUMMYQUBO:
            assert (
                problem_name == ProblemName.DUMMYPROBLEM
            ), f"ProblemName ({problem_name}) and MipModelName ({qubo_model_name}) don't match."
            for member in DummyParameter:
                assert (
                    member.value in model_parameters
                ), f"{member.value} not contained in model_parameters of {QUBOModelName.DUMMYQUBO}"
            model = DummyQUBOModel(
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
            raise ValueError(f"{qubo_model_name} is not a valid QUBOModel Name.")

    return model
