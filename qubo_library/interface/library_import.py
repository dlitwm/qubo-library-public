import ast
import json
import os

from qubo_library.benchmark.model_variant import model_variants_from_library
from qubo_library.enums.modelnames import MIPModelName
from qubo_library.enums.problemnames import ProblemName
from qubo_library.enums.solvernames import SolverName
from qubo_library.enums.solvertypes import SolverType


def _expected_reruns_for_pair(library: dict, solver_name: str, model_name: str) -> int:
    if model_name in MIPModelName._value2member_map_:
        return 1
    if solver_name == SolverName.GUROBIQUBOSOLVER.value:
        return 1
    return int(library.get("num_reruns_qubo", 1))


def read_library_return_solutions(problem_name: ProblemName, library_number: int):
    """Reads a library folder and returns the solutions computed.

    Parameters
    ----------
    problem_name : ProblemName
        The problem name, see enum Problemnames
    library_number : int
        Number of the library to check
    """
    information = {}
    sanity, _missing = sanity_check(problem_name, library_number)
    print(_missing)

    assert sanity, "Sanity Check is false."

    problem_path = f"qubo_library/data/usecases/{problem_name.value}"
    library_dir = f"Library_{library_number}"
    with open(
        f"{problem_path}/Instances/{library_dir}/{problem_name.value}_checklist.json"
    ) as file:
        checklist = json.load(file)
    with open(
        f"{problem_path}/Instances/{library_dir}/{problem_name.value}_library.json"
    ) as file:
        library = json.load(file)
    with open(
        f"{problem_path}/Solutions/{library_dir}/{problem_name.value}_solver_model_pairs.json"
    ) as file:
        solver_model_pairs = json.load(file)
    information.update(
        {
            "num_reruns_qubo": library["num_reruns_qubo"],
            "solvers": {},
            "model_names_by_pair": {},
            "solver_model_combinations": list(solver_model_pairs.keys()),
        }
    )
    solutions = {}

    model_variants = model_variants_from_library(library)
    variants_by_title = {variant.title: variant for variant in model_variants}
    for instance_id in library["instance_ids"]:
        problem_id = library["instance_ids"][instance_id]["problem_filename"].split(
            "_"
        )[1]
        solutions.update({instance_id: {"problem_id": problem_id}})
        for pair in checklist[instance_id]["solver_model_combinations_done"]:
            if pair not in solver_model_pairs:
                raise ValueError(f"Pair {pair} not found in solver_model_pairs.")
            solver_title, model_title = ast.literal_eval(pair)
            if model_title not in variants_by_title:
                raise ValueError(
                    f"Model variant {model_title!r} is not in the library."
                )
            model_variant = variants_by_title[model_title]
            solver_name = solver_model_pairs[pair]["solver"]
            model_name = solver_model_pairs[pair].get(
                "model", model_variant.model_name.value
            )
            if model_name != model_variant.model_name.value:
                raise ValueError(
                    f"Pair {pair} records model {model_name!r}, but the library "
                    f"variant uses {model_variant.model_name.value!r}."
                )

            if solver_name not in information["solvers"]:
                information["solvers"].update({solver_title: solver_name})
            information["model_names_by_pair"][pair] = model_name
            solutions[instance_id].update({pair: {}})
            model_filename = library["instance_ids"][instance_id][
                "model_filenames"
            ].get(model_title)
            if model_filename is None:
                raise ValueError(
                    f"Model variant {model_title!r} is missing for instance {instance_id}."
                )
            with open(
                f"{problem_path}/Instances/{library_dir}/{model_filename}.json"
            ) as file:
                model_file = json.load(file)
            num_variables = model_file["Num_Variables"]

            values = {}
            problem_values = {}
            feasible = {}
            runtimes = {}
            qpu_access_times = {}
            chain_break_fraction_means = {}
            chain_break_fraction_maxes = {}
            has_solution = {}
            model_instance_id = None

            for file in checklist[instance_id]["solver_model_combinations_done"][pair]:
                index = int(file.split("_")[-1])

                with open(
                    f"{problem_path}/Solutions/{library_dir}/{file}.json"
                ) as file:
                    solution_file = json.load(file)
                if model_instance_id is None:
                    model_instance_id = str(solution_file.get("model_instance_id"))
                values.update({index: solution_file["value"]})
                solution_information = (
                    solution_file.get("information", {})
                    if isinstance(solution_file, dict)
                    else {}
                )
                objective_value = solution_information.get(
                    "problem_value", solution_file["value"]
                )
                problem_values.update({index: objective_value})
                chain_break_fraction_mean = solution_information.get(
                    "chain_break_fraction_mean"
                )
                if chain_break_fraction_mean is not None:
                    chain_break_fraction_means[index] = chain_break_fraction_mean
                chain_break_fraction_max = solution_information.get(
                    "chain_break_fraction_max"
                )
                if chain_break_fraction_max is not None:
                    chain_break_fraction_maxes[index] = chain_break_fraction_max
                if solver_name in SolverType.MIP.value:
                    feasible.update({index: True})
                    has_solution.update({index: True})
                    qpu_access_times.update({index: 0})
                elif solver_name in SolverType.CQM.value:
                    qpu_access_times.update(
                        {
                            index: float(
                                solution_file["information"]["timing"][
                                    "qpu_access_time"
                                ]
                            )
                            / 10**6
                        }
                    )
                    if solution_file["solution"] is None:
                        has_solution.update({index: False})
                        feasible.update({index: False})
                    else:
                        has_solution.update({index: True})
                        feasible.update({index: True})
                else:
                    if (
                        solver_name == SolverName.DWAVEQUANTUMSOLVER.value
                        or solver_name == SolverName.DWAVEQUANTUMPROTOTYPE23.value
                        or solver_name == SolverName.DWAVEQUANTUMTEST.value
                        or solver_name == SolverName.LEAPHYBRIDBQMSOLVER.value
                    ):
                        qpu_access_times.update(
                            {
                                index: float(
                                    solution_file["information"]["timing"][
                                        "qpu_access_time"
                                    ]
                                )
                                / 10**6
                            }
                        )
                    else:
                        qpu_access_times.update({index: 0})
                    if solution_file["solution"] is None:
                        has_solution.update({index: False})
                        feasible.update({index: False})
                    else:
                        has_solution.update({index: True})
                        if sum(solution_file["information"]["penalty_values"]) > 0:
                            feasible.update({index: False})
                        else:
                            feasible.update({index: True})
                runtimes.update({index: solution_file["runtime"]})

            solutions[instance_id][pair].update(
                {
                    "num_variables": num_variables,
                    "values": values,
                    "problem_values": problem_values,
                    "feasible": feasible,
                    "has_solution": has_solution,
                    "runtimes": runtimes,
                    "qpu_access_times": qpu_access_times,
                    "chain_break_fraction_means": chain_break_fraction_means,
                    "chain_break_fraction_maxes": chain_break_fraction_maxes,
                    "model_instance_id": model_instance_id,
                }
            )

    return solutions, information


def sanity_check(
    problem_name: ProblemName, library_number: int
) -> tuple[bool, list[str]]:
    """
    Verify that the checklist matches with the computed instances and that all files are there.

    Parameters
    ----------
    problem_name : ProblemName
        The problem name, see enum Problemnames
    library_number : int
        Number of the library to check

    Returns
    -------
    tuple[bool, list[str]]
        True, [] if computed list is complete, false and the list of non-computed instances else.
    """

    problem_path = f"qubo_library/data/usecases/{problem_name.value}"
    library_dir = f"Library_{library_number}"

    assert problem_name in ProblemName, f"Problem Name {problem_name.value} unknown."
    assert os.path.isdir(
        f"{problem_path}/Instances/{library_dir}"
    ), "Library Folder 'Instances' with number {library_number} of problem {problem_name.value} does not exist."
    assert os.path.isdir(
        f"{problem_path}/Solutions/{library_dir}"
    ), "Library Folder 'Solutions' with number {library_number} of problem {problem_name.value} does not exist."

    assert os.path.exists(
        f"{problem_path}/Instances/{library_dir}/{problem_name.value}_checklist.json"
    ), f"Checklist File of library with number {library_number} of problem {problem_name.value} missing."
    assert os.path.exists(
        f"{problem_path}/Instances/{library_dir}/{problem_name.value}_library.json"
    ), f"Library file of library with number {library_number} of problem {problem_name.value} missing."

    with open(
        f"{problem_path}/Instances/{library_dir}/{problem_name.value}_checklist.json"
    ) as file:
        checklist = json.load(file)

    with open(
        f"{problem_path}/Instances/{library_dir}/{problem_name.value}_library.json"
    ) as file:
        library = json.load(file)
    with open(
        f"{problem_path}/Solutions/{library_dir}/{problem_name.value}_solver_model_pairs.json"
    ) as file:
        solver_model_pairs = json.load(file)

    # Check that all files in the checklist exist.
    num_files = 0
    for instance_key in checklist:
        for solver_model_combination in checklist[instance_key][
            "solver_model_combinations_done"
        ]:
            for filename in checklist[instance_key]["solver_model_combinations_done"][
                solver_model_combination
            ]:
                assert os.path.exists(
                    f"{problem_path}/Solutions/{library_dir}/{filename}.json"
                ), f"File {filename} missing."
                num_files += 1

    print(
        f"All {num_files} files in checklist exist. Checking completeness of checklist..."
    )
    N = library["N"]
    num_problems_per_size = library["num_problems_per_size"]
    all_solver_model_combinations = []
    for key in checklist:
        all_solver_model_combinations += list(
            checklist[key]["solver_model_combinations_done"].keys()
        )
    all_solver_model_combinations = list(set(all_solver_model_combinations))
    all_solver_model_combinations.sort()

    model_variants = model_variants_from_library(library)
    variants_by_title = {variant.title: variant for variant in model_variants}
    solutions_missing = []
    for n in N:
        for i in range(num_problems_per_size):
            assert (
                str((n, i)) in library["instance_ids"]
            ), f"The instance {(n, i)} is not contained in the library."
            problem_filename = library["instance_ids"][str((n, i))]["problem_filename"]
            problem_id = problem_filename.split("_")[1]
            model_ids = {}
            for variant in model_variants:
                model_title = variant.title
                assert (
                    model_title
                    in library["instance_ids"][str((n, i))]["model_filenames"]
                ), f"Model variant {model_title} not found in instance_id {(n, i)} of library."
                model_filename = library["instance_ids"][str((n, i))][
                    "model_filenames"
                ][model_title]
                with open(
                    f"{problem_path}/Instances/{library_dir}/{model_filename}.json"
                ) as file:
                    model_file = json.load(file)
                model_type = model_file["Model_Type"]
                model_id = model_file["Unique_" + model_type + "Model_Identifier"]
                model_ids[model_title] = model_id

            for solver_model_combination in all_solver_model_combinations:
                solver_title, model_title = ast.literal_eval(solver_model_combination)
                if (
                    solver_model_combination
                    not in checklist[str((n, i))]["solver_model_combinations_done"]
                ):
                    print(
                        f"Solver {solver_model_combination} not done for instance {(n, i)}"
                    )
                else:
                    if model_title not in variants_by_title:
                        raise ValueError(
                            f"Model variant {model_title!r} from pair "
                            f"{solver_model_combination} is not in the library."
                        )
                    variant = variants_by_title[model_title]
                    done_list = checklist[str((n, i))][
                        "solver_model_combinations_done"
                    ][solver_model_combination]
                    solver_name = solver_model_pairs.get(
                        solver_model_combination, {}
                    ).get("solver", solver_title)
                    model_name = solver_model_pairs.get(
                        solver_model_combination, {}
                    ).get("model", variant.model_name.value)
                    if model_name != variant.model_name.value:
                        raise ValueError(
                            f"Pair {solver_model_combination} records model "
                            f"{model_name!r}, but the library variant uses "
                            f"{variant.model_name.value!r}."
                        )

                    expected_reruns = _expected_reruns_for_pair(
                        library, solver_name, model_name
                    )
                    model_variant_suffix = variant.filename_suffix
                    for j in range(expected_reruns):
                        candidate_filenames = [
                            f"PID_{problem_id}-MID_{model_ids[model_title]}{model_variant_suffix}_{solver_title}_sol_{j}",
                            f"PID_{problem_id}-MID_{model_ids[model_title]}{model_variant_suffix}_{solver_name}_sol_{j}",
                        ]
                        if not any(
                            filename_instance in done_list
                            for filename_instance in candidate_filenames
                        ):
                            solutions_missing.append(candidate_filenames[0])

    if len(solutions_missing) == 0:
        print("Sanity Check passed: All solutions are computed.")
    else:
        print(f"Sanity Check failed: {len(solutions_missing)} solutions are missing.")
    return len(solutions_missing) == 0, solutions_missing


def get_gurobi_log_filename(
    problem_name: ProblemName,
    library_number: int,
    problem_instance_id: str,
    model_instance_id: str | None = None,
):
    path = f"qubo_library/data/usecases/{problem_name.value}/Solutions/Library_{library_number}"
    # find file that contains both problem_instance_id and GurobiLog in its name

    for filename in os.listdir(path):
        if problem_instance_id in filename and "GurobiLog" in filename:
            if model_instance_id is not None and model_instance_id not in filename:
                continue
            return filename
