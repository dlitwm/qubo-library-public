import json
import math
import os
import warnings

from qubo_library.benchmark.instance_generator import (
    generate_grid_independent_set_instance,
    generate_random_container_scheduling_instance,
    generate_random_dummy_instance,
    generate_random_independent_set_instance,
    generate_random_maximum_cut_instance,
    generate_random_portfolio_optimization_instance,
    generate_random_vehicle_routing_instance,
    generate_random_weighted_independent_set_instance,
)
from qubo_library.benchmark.model_variant import (
    ModelVariant,
    model_variants_from_library,
)
from qubo_library.build import model_builder
from qubo_library.enums.modelnames import MIPModelName, QUBOModelName
from qubo_library.enums.modelsolvermap import ModelKind, model_kind
from qubo_library.enums.parameters import (
    PortfolioOptimizationParameter,
)
from qubo_library.enums.problemmodelmap import PROBLEM_MODELS
from qubo_library.enums.problemnames import ProblemName
from qubo_library.interface.exporter import (
    export_model,
    export_problem,
)


def _library_paths(
    problem_name: ProblemName, library_number: int
) -> tuple[str, str, str]:
    path = f"qubo_library/data/usecases/{problem_name.value}/Instances/Library_{library_number}"
    filename_library = f"{problem_name.value}_library"
    filename_checklist = f"{problem_name.value}_checklist"
    return path, filename_library, filename_checklist


def _resolve_model_variants(library: dict) -> list[ModelVariant]:
    if "model_variants" in library:
        return model_variants_from_library(library)

    model_names = library.get("model_names", PROBLEM_MODELS[library["problem_name"]])
    return model_variants_from_library({**library, "model_names": model_names})


def _configured_model_choices(problem_name: ProblemName, kwargs: dict) -> dict:
    model_variants = kwargs.get("model_variants")
    models = kwargs.get("models")
    if model_variants is not None:
        if models is not None:
            raise ValueError("Pass either model_variants or models, not both.")
        return {"model_variants": model_variants}
    return {
        "model_names": (models if models is not None else PROBLEM_MODELS[problem_name])
    }


def _export_instance(
    path: str,
    problem_name: ProblemName,
    model_names: list | None,
    instance_payload: dict,
    model_variants: list[ModelVariant] | None = None,
) -> dict:
    model_parameters = instance_payload["model_parameters"]
    if model_variants is None:
        model_variants = [
            ModelVariant.from_value(model_name) for model_name in model_names or []
        ]
    if not model_variants:
        raise ValueError(
            "At least one model variant is required to export an instance."
        )

    penalty_factors_by_variant = instance_payload.get("penalty_factors_by_variant", {})
    if not isinstance(penalty_factors_by_variant, dict):
        raise TypeError("penalty_factors_by_variant must be a mapping by model title.")
    unknown_variant_titles = set(penalty_factors_by_variant) - {
        variant.title for variant in model_variants
    }
    if unknown_variant_titles:
        raise ValueError(
            "Penalty factors provided for unknown model variants: "
            f"{sorted(unknown_variant_titles)}"
        )

    model_filenames = {}
    problem_exported = False
    unique_problem_identifier = None

    for variant in model_variants:
        has_variant_penalties = variant.title in penalty_factors_by_variant
        if has_variant_penalties and model_kind(variant.model_name) != ModelKind.QUBO:
            raise ValueError(
                f"Penalty factors can only be set for QUBO variants: {variant.title}"
            )
        penalty_factors = penalty_factors_by_variant.get(
            variant.title, instance_payload.get("penalty_factors")
        )
        model = model_builder.build_model(
            problem_name=problem_name,
            model_name=variant.model_name,
            model_parameters=model_parameters,
            penalty_factors=penalty_factors,
        )
        if not problem_exported:
            unique_problem_identifier = export_problem(model, path=path)
            problem_exported = True
        filename = (
            f"{variant.model_name.value}{variant.filename_suffix}_"
            f"{unique_problem_identifier}"
        )
        export_model(
            model=model,
            unique_problem_identifier=unique_problem_identifier,
            path=path,
            filename=filename,
        )
        model_filenames[variant.title] = filename

    return {
        "problem_filename": "Problem_" + str(unique_problem_identifier),
        "model_filenames": model_filenames,
    }


def append_to_library(library: dict, library_number: int = 0) -> None:
    """Append missing instances to an existing library without touching existing artifacts.

    Existing problem/model files, checklist entries, and computed solutions remain untouched.
    Only instance keys not yet present in the library are exported and registered.
    """

    path, filename_library, filename_checklist = _library_paths(
        library["problem_name"], library_number
    )
    assert os.path.exists(
        path
    ), f"Library path {path} not existing. Create the library first."

    library_file = f"{path}/{filename_library}.json"
    checklist_file = f"{path}/{filename_checklist}.json"
    assert os.path.exists(library_file), f"Library file {library_file} missing."
    assert os.path.exists(checklist_file), f"Checklist file {checklist_file} missing."

    with open(library_file, "r") as infile:
        existing_library = json.load(infile)
    with open(checklist_file, "r") as infile:
        existing_checklist = json.load(infile)

    existing_problem = existing_library["problem_name"]
    incoming_problem = library["problem_name"].value
    assert (
        existing_problem == incoming_problem
    ), f"Cannot append problem {incoming_problem} to existing library for {existing_problem}."

    existing_variants = model_variants_from_library(existing_library)
    incoming_variants = _resolve_model_variants(library)
    existing_variant_specs = [variant.to_dict() for variant in existing_variants]
    incoming_variant_specs = [variant.to_dict() for variant in incoming_variants]
    assert existing_variant_specs == incoming_variant_specs, (
        "Appending with different model variants is currently not supported. "
        f"Existing: {existing_variant_specs}; incoming: {incoming_variant_specs}"
    )

    existing_instance_ids = existing_library.get("instance_ids", {})
    missing_keys = [
        key for key in library["instances"] if key not in existing_instance_ids
    ]

    for key in missing_keys:
        exported_instance = _export_instance(
            path=path,
            problem_name=library["problem_name"],
            model_names=None,
            instance_payload=library["instances"][key],
            model_variants=incoming_variants,
        )
        existing_instance_ids[key] = exported_instance
        existing_checklist[key] = {"solver_model_combinations_done": {}}

    merged_sizes = sorted(
        {int(n) for n in existing_library.get("N", [])}
        | {int(n) for n in library.get("N", [])}
    )
    existing_library["N"] = merged_sizes
    existing_library["num_problems_per_size"] = max(
        int(existing_library.get("num_problems_per_size", 0)),
        int(library.get("num_problems_per_size", 0)),
    )
    existing_library["num_instances"] = len(existing_instance_ids)
    existing_library["num_reruns_qubo"] = max(
        int(existing_library.get("num_reruns_qubo", 0)),
        int(library.get("num_reruns_qubo", 0)),
    )
    existing_library["instance_ids"] = existing_instance_ids

    with open(library_file, "w") as outfile:
        json.dump(existing_library, outfile, indent=4)
    with open(checklist_file, "w") as outfile:
        json.dump(existing_checklist, outfile, indent=4)


def generate_and_dump_library(library: dict, library_number: int = 0) -> None:
    """_summary_

    Parameters
    ----------
    library : dict
        _description_
    library_number : int, optional
        _description_, by default 0
    """
    path, filename_library, filename_checklist = _library_paths(
        library["problem_name"], library_number
    )
    if not os.path.exists(path):
        os.makedirs(path)
    else:
        warnings.warn(
            f"(!) Library in Path {path} already exists, aborting... \n\
                      If you want to create library with this number, delete folder Library_{library_number}."
        )
        return

    instance_ids = {}
    model_variants = _resolve_model_variants(library)
    model_names = list(dict.fromkeys(variant.model_name for variant in model_variants))
    for key in library["instances"]:
        instance_ids.update(
            {
                key: _export_instance(
                    path=path,
                    problem_name=library["problem_name"],
                    model_names=None,
                    instance_payload=library["instances"][key],
                    model_variants=model_variants,
                )
            }
        )

    library_to_dump = {
        "problem_name": library["problem_name"].value,
        "model_names": [model_name.value for model_name in model_names],
        "N": library["N"],
        "num_problems_per_size": library["num_problems_per_size"],
        "num_instances": library["num_instances"],
        "num_reruns_qubo": library["num_reruns_qubo"],
        "instance_ids": instance_ids,
    }
    if "model_variants" in library:
        library_to_dump["model_variants"] = [
            variant.to_dict() for variant in model_variants
        ]

    with open(f"{path}/{filename_library}.json", "w+") as outfile:
        json.dump(library_to_dump, outfile, indent=4)

    checklist = {
        instance: {"solver_model_combinations_done": {}}
        for instance in library["instances"]
    }
    with open(f"{path}/{filename_checklist}.json", "w+") as outfile:
        json.dump(checklist, outfile, indent=4)


def generate_maximum_cut_library(library_number: int = 0, dump=True, **kwargs) -> dict:
    """Generates a library of random maximum cut instances.

    Parameters
    ----------
    library_number : int, optional
        _description_, by default 0
    dump : bool, optional
        True, if the library should be saved, by default True

    Returns
    -------
    dict
        The benchmark library
    """
    N = [5 * i for i in range(1, 21)]
    num_problems_per_size = 5
    num_reruns_qubo = 5
    instances = {}

    for n in N:
        for j in range(num_problems_per_size):
            instances.update(
                {
                    str((n, j)): {
                        "model_parameters": generate_random_maximum_cut_instance(n),
                        "penalty_factors": [],
                    }
                }
            )

    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.MAXIMUMCUTPROBLEM,
        **_configured_model_choices(ProblemName.MAXIMUMCUTPROBLEM, kwargs),
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
    }

    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


def generate_hard_maximum_cut_library(
    library_number: int = 100, dump=True, **kwargs
) -> dict:
    """Generates a library of random maximum cut instances.

    Parameters
    ----------
    library_number : int, optional
        _description_, by default 0
    dump : bool, optional
        True, if the library should be saved, by default True

    Returns
    -------
    dict
        The benchmark library
    """
    N = [60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160]
    num_problems_per_size = 1
    num_reruns_qubo = 1
    instances = {}

    for n in N:
        for j in range(num_problems_per_size):
            instances.update(
                {
                    str((n, j)): {
                        "model_parameters": generate_random_maximum_cut_instance(
                            n, z=0.0
                        ),
                        "penalty_factors": [],
                    }
                }
            )

    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.MAXIMUMCUTPROBLEM,
        **_configured_model_choices(ProblemName.MAXIMUMCUTPROBLEM, kwargs),
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
    }

    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


def generate_maximum_cut_test_library(
    library_number: int = 10, dump=True, **kwargs
) -> dict:
    """Generates a small library of random maximum cut instances for testing purpose.

    Parameters
    ----------
    library_number : int, optional
        _description_, by default 10
    dump : bool, optional
        True, if the library should be saved, by default True

    Returns
    -------
    dict
        The benchmark library
    """

    N = [10 * i for i in range(4, 10)]
    num_problems_per_size = 1
    num_reruns_qubo = 1
    instances = {}

    for n in N:
        for j in range(num_problems_per_size):
            instances.update(
                {
                    str((n, j)): {
                        "model_parameters": generate_random_maximum_cut_instance(n),
                        "penalty_factors": [],
                    }
                }
            )

    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.MAXIMUMCUTPROBLEM,
        **_configured_model_choices(ProblemName.MAXIMUMCUTPROBLEM, kwargs),
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
    }

    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


def generate_grid_independent_set_library(
    library_number: int = 0, dump=True, num_reruns_qubo=1000
) -> list:
    """Generates a library of one independent set problem, which is a 10 x 10 grid graph.

    Parameters
    ----------
    library_number : int, optional
        _description_, by default 0
    dump : bool, optional
        True, if the library should be saved, by default True

    Returns
    -------
    dict
        The benchmark library
    """
    N = [10]
    num_problems_per_size = 1
    instances = {}

    for n in N:
        for j in range(num_problems_per_size):
            instances.update(
                {
                    str((n, j)): {
                        "model_parameters": generate_grid_independent_set_instance(n),
                        "penalty_factors": [100],
                    }
                }
            )

    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
    }

    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


def generate_weighted_independent_set_library(
    library_number: int = 0, dump=True, **kwargs
) -> list:
    """Generates a library of random weighted independent set problems.

    Parameters
    ----------
    library_number : int, optional
        _description_, by default 0
    dump : bool, optional
        True, if the library should be saved, by default True

    Returns
    -------
    dict
        The benchmark library
    """

    N = [5 * i for i in range(1, 6)]
    num_problems_per_size = 5
    num_reruns_qubo = 5
    instances = {}

    for n in N:
        for j in range(num_problems_per_size):
            instances.update(
                {
                    str((n, j)): {
                        "model_parameters": generate_random_weighted_independent_set_instance(
                            n
                        ),
                        "penalty_factors": [100],
                    }
                }
            )

    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
        **_configured_model_choices(ProblemName.MAXIMUMINDEPENDENTSETPROBLEM, kwargs),
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
    }

    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


def generate_independent_set_library(
    library_number: int = 0, dump=True, **kwargs
) -> list:
    """Generates a library of random independent set problems.

    Parameters
    ----------
    library_number : int, optional
        _description_, by default 0
    dump : bool, optional
        True, if the library should be saved, by default True

    Returns
    -------
    dict
        The benchmark library
    """

    N = [5 * i for i in range(1, 21)]
    num_problems_per_size = 5
    num_reruns_qubo = 5
    instances = {}

    for n in N:
        for j in range(num_problems_per_size):
            instances.update(
                {
                    str((n, j)): {
                        "model_parameters": generate_random_independent_set_instance(n),
                        "penalty_factors": [100],
                    }
                }
            )

    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
        **_configured_model_choices(ProblemName.MAXIMUMINDEPENDENTSETPROBLEM, kwargs),
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
    }

    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


def generate_independent_set_test_library(
    library_number: int = 10, dump=True, **kwargs
) -> list:
    """Generates a small library of random independent set problems for testing purpose.

    Parameters
    ----------
    library_number : int, optional
        _description_, by default 10
    dump : bool, optional
        True, if the library should be saved, by default True

    Returns
    -------
    dict
        The benchmark library
    """

    N = [20 * i for i in range(1, 3)]
    num_problems_per_size = 1
    num_reruns_qubo = 3
    instances = {}

    for n in N:
        for j in range(num_problems_per_size):
            instances.update(
                {
                    str((n, j)): {
                        "model_parameters": generate_random_independent_set_instance(n),
                        "penalty_factors": [100],
                    }
                }
            )

    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
        **_configured_model_choices(ProblemName.MAXIMUMINDEPENDENTSETPROBLEM, kwargs),
    }

    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


def generate_vehicle_routing_library(
    library_number: int = 0, dump=True, **kwargs
) -> list:
    """Generates a library of random vehicle routing instances.

    Parameters
    ----------
    library_number : int, optional
        _description_, by default 0
    dump : bool, optional
        True, if the library should be saved, by default True

    Returns
    -------
    dict
        The benchmark library
    """

    N = [5, 6, 7, 8, 9]
    num_cars = [2 for _ in range(len(N))]
    capacity = [math.floor(N[i] / 2) + 1 for i in range(len(N))]
    num_problems_per_size = 20
    num_reruns_qubo = 5
    instances = {}

    for i in range(len(N)):
        for j in range(num_problems_per_size):
            instances.update(
                {
                    str((N[i], j)): {
                        "model_parameters": generate_random_vehicle_routing_instance(
                            N[i], num_cars[i], capacity[i]
                        ),
                        "penalty_factors": [100 for _ in range(4)],
                    }
                }
            )

    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.VEHICLEROUTINGPROBLEM,
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
        **_configured_model_choices(ProblemName.VEHICLEROUTINGPROBLEM, kwargs),
    }
    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


def generate_vehicle_routing_library_large(
    library_number: int = 0, dump=True, **kwargs
) -> list:
    """Generates a small library of large vehicle routing instances.

    Parameters
    ----------
    library_number : int, optional
        _description_, by default 0
    dump : bool, optional
        True, if the library should be saved, by default True

    Returns
    -------
    dict
        The benchmark library
    """

    N = [50, 100, 150]
    num_cars = [5, 10, 15]
    capacity = [math.floor(N[i] / 2) + 1 for i in range(len(N))]
    num_problems_per_size = 1
    num_reruns_qubo = 5
    instances = {}

    for i in range(len(N)):
        for j in range(num_problems_per_size):
            instances.update(
                {
                    str((N[i], j)): {
                        "model_parameters": generate_random_vehicle_routing_instance(
                            N[i], num_cars[i], capacity[i]
                        ),
                        "penalty_factors": [100 for _ in range(4)],
                    }
                }
            )

    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.VEHICLEROUTINGPROBLEM,
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
        **_configured_model_choices(ProblemName.VEHICLEROUTINGPROBLEM, kwargs),
    }
    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


def generate_traveling_salesman_library(
    library_number: int = 0, dump=True, **kwargs
) -> list:
    """Generates a library of random traveling salesman problems.

    Parameters
    ----------
    library_number : int, optional
        _description_, by default 0
    dump : bool, optional
        True, if the library should be saved, by default True

    Returns
    -------
    dict
        The benchmark library
    """

    N = [4, 5, 6, 7, 8, 9, 10]
    num_cars = [1 for _ in range(len(N))]
    capacity = [N[i] for i in range(len(N))]
    num_problems_per_size = 20
    num_reruns_qubo = 5
    instances = {}

    for i in range(len(N)):
        for j in range(num_problems_per_size):
            instances.update(
                {
                    str((N[i], j)): {
                        "model_parameters": generate_random_vehicle_routing_instance(
                            N[i], num_cars[i], capacity[i]
                        ),
                        "penalty_factors": [100 for _ in range(4)],
                    }
                }
            )

    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.VEHICLEROUTINGPROBLEM,
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
        **_configured_model_choices(ProblemName.VEHICLEROUTINGPROBLEM, kwargs),
    }

    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


def generate_traveling_salesman_test_library(
    library_number: int = 10, dump=True, **kwargs
) -> list:
    """Generates a small library of random traveling salesman instances for testing purpose.

    Parameters
    ----------
    library_number : int, optional
        _description_, by default 10
    dump : bool, optional
        True, if the library should be saved, by default True

    Returns
    -------
    dict
        The benchmark library
    """

    N = [4, 6, 8]
    num_cars = [1 for _ in range(len(N))]
    capacity = [N[i] for i in range(len(N))]
    num_problems_per_size = 1
    num_reruns_qubo = 3
    instances = {}

    for i in range(len(N)):
        for j in range(num_problems_per_size):
            instances.update(
                {
                    str((N[i], j)): {
                        "model_parameters": generate_random_vehicle_routing_instance(
                            N[i], num_cars[i], capacity[i]
                        ),
                        "penalty_factors": [100 for _ in range(4)],
                    }
                }
            )

    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.VEHICLEROUTINGPROBLEM,
        "qubo_model_name": QUBOModelName.VEHICLEROUTINGQUBO,
        "mip_model_name": MIPModelName.VEHICLEROUTINGMIP,
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
        **_configured_model_choices(ProblemName.VEHICLEROUTINGPROBLEM, kwargs),
    }

    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


def generate_container_scheduling_library(
    library_number: int = 0, dump=True, **kwargs
) -> list:
    """Generates a library of random container scheduling instances.

    Parameters
    ----------
    library_number : int, optional
        _description_, by default 0
    dump : bool, optional
        True, if the library should be saved, by default True

    Returns
    -------
    dict
        The benchmark library
    """
    num_problems_per_size = 20
    num_reruns_qubo = 5
    instances = {}
    N = [3, 4, 5, 6, 7]
    for i in range(len(N)):
        for j in range(num_problems_per_size):
            instances.update(
                {
                    str((N[i], j)): {
                        "model_parameters": generate_random_container_scheduling_instance(
                            N[i], N[i] * 3, int(N[i] / 2)
                        ),
                        "penalty_factors": [100 for _ in range(4)],
                    }
                }
            )
    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.CONTAINERSCHEDULINGPROBLEM,
        "qubo_model_name": QUBOModelName.CONTAINERSCHEDULINGQUBO,
        "mip_model_name": MIPModelName.CONTAINERSCHEDULINGMIP,
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
        **_configured_model_choices(ProblemName.CONTAINERSCHEDULINGPROBLEM, kwargs),
    }

    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


def generate_portfolio_optimization_library(
    library_number: int = 0, dump=True, **kwargs
) -> list:
    """Generates a library of random portfolio optimization instances.

    Parameters
    ----------
    library_number : int, optional
        _description_, by default 0
    dump : bool, optional
        True, if the library should be saved, by default True

    Returns
    -------
    dict
        The benchmark library
    """

    num_problems_per_size = 10
    num_reruns_qubo = 5
    instances = {}
    N = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    for i in range(len(N)):
        for j in range(num_problems_per_size):
            model_parameters = generate_random_portfolio_optimization_instance(
                N[i], max(2, int(N[i] / 2))
            )
            instances.update(
                {
                    str((N[i], j)): {
                        "model_parameters": model_parameters,
                        "penalty_factors": [
                            2
                            * max(
                                max(
                                    model_parameters[
                                        PortfolioOptimizationParameter.WEIGHTSVALUES
                                    ][r][s][1]
                                    for s in range(max(2, int(N[i] / 3)))
                                )
                                for r in range(N[i])
                            )
                            for _ in range(3)
                        ],
                    }
                }
            )
    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
        "qubo_model_name": QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO,
        "mip_model_name": MIPModelName.PORTFOLIOOPTIMIZATIONMIP,
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
        **_configured_model_choices(ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM, kwargs),
    }

    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


def generate_portfolio_optimization_test_library(
    library_number: int = 10, dump=True, **kwargs
) -> list:
    """Generates a small library of portfolio optimization instances for testing purpose.

    Parameters
    ----------
    library_number : int, optional
        _description_, by default 10
    dump : bool, optional
        True, if the library should be saved, by default True

    Returns
    -------
    dict
        The benchmark library
    """

    num_problems_per_size = 1
    num_reruns_qubo = 3
    instances = {}
    N = [2, 4, 6]
    for i in range(len(N)):
        for j in range(num_problems_per_size):
            model_parameters = generate_random_portfolio_optimization_instance(
                N[i], max(2, int(N[i] / 2))
            )
            penalty_factors = [
                2
                * max(
                    max(
                        model_parameters[PortfolioOptimizationParameter.WEIGHTSVALUES][
                            r
                        ][s][1]
                        for s in range(max(2, int(N[i] / 3)))
                    )
                    for r in range(N[i])
                )
                for _ in range(3)
            ]
            # penalty_factors = [50000, 50000, 50000]
            instances.update(
                {
                    str((N[i], j)): {
                        "model_parameters": model_parameters,
                        "penalty_factors": penalty_factors,
                    }
                }
            )
    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
        "qubo_model_name": QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO,
        "mip_model_name": MIPModelName.PORTFOLIOOPTIMIZATIONMIP,
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
        **_configured_model_choices(ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM, kwargs),
    }

    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


def generate_dummy_library(library_number: int = 0, dump=True, **kwargs) -> list:
    N = [i for i in range(100)]
    num_problems_per_size = 1
    num_reruns_qubo = 5
    instances = {}
    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.DUMMYPROBLEM,
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
        **_configured_model_choices(ProblemName.DUMMYPROBLEM, kwargs),
    }
    for n in N:
        for j in range(num_problems_per_size):
            instances.update(
                {
                    str((n, j)): {
                        "model_parameters": generate_random_dummy_instance(n),
                        "penalty_factors": [],
                    }
                }
            )

    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


def generate_cqm_mis_test_library(
    library_number: int = 299, dump=True, **kwargs
) -> list:
    """Generates a small library of random independent set problems for testing purpose.

    Parameters
    ----------
    library_number : int, optional
        _description_, by default 10
    dump : bool, optional
        True, if the library should be saved, by default True

    Returns
    -------
    dict
        The benchmark library
    """

    N = [5 * i for i in range(1, 3)]
    num_problems_per_size = 1
    num_reruns_qubo = 3
    instances = {}

    for n in N:
        for j in range(num_problems_per_size):
            instances.update(
                {
                    str((n, j)): {
                        "model_parameters": generate_random_independent_set_instance(n),
                        "penalty_factors": [100],
                    }
                }
            )

    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
        **_configured_model_choices(ProblemName.MAXIMUMINDEPENDENTSETPROBLEM, kwargs),
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
    }

    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


def generate_cqm_vehicle_routing_test_library(
    library_number: int = 1002, dump=True, **kwargs
) -> list:
    """Generates a library of random vehicle routing instances.

    Parameters
    ----------
    library_number : int, optional
        _description_, by default 0
    dump : bool, optional
        True, if the library should be saved, by default True

    Returns
    -------
    dict
        The benchmark library
    """

    N = [25]
    num_cars = [4]
    capacity = [math.floor(N[i] / 2) + 1 for i in range(len(N))]
    num_problems_per_size = 1
    num_reruns_qubo = 2
    instances = {}

    for i in range(len(N)):
        for j in range(num_problems_per_size):
            instances.update(
                {
                    str((N[i], j)): {
                        "model_parameters": generate_random_vehicle_routing_instance(
                            N[i], num_cars[i], capacity[i]
                        )
                    }
                }
            )

    num_instances = len(instances)
    library = {
        "problem_name": ProblemName.VEHICLEROUTINGPROBLEM,
        "N": N,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": num_instances,
        "num_reruns_qubo": num_reruns_qubo,
        "instances": instances,
        **_configured_model_choices(ProblemName.VEHICLEROUTINGPROBLEM, kwargs),
    }
    if dump:
        generate_and_dump_library(library=library, library_number=library_number)

    return library


if __name__ == "__main__":
    lib = generate_cqm_vehicle_routing_test_library(library_number=1004)
