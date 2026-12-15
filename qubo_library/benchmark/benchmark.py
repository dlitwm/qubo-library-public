import json
import os
import shutil
from collections.abc import Sequence

from qubo_library.benchmark.model_variant import (
    ModelVariant,
    model_variants_from_library,
)
from qubo_library.enums.modelnames import (
    MIPModelName,
    ModelName,
)
from qubo_library.enums.modelsolvermap import validate_selection
from qubo_library.enums.problemnames import ProblemName
from qubo_library.enums.solvernames import SolverName
from qubo_library.interface.importer import import_model
from qubo_library.solve.solver import Solver


def _get_solver_model_reruns(
    library: dict, solver: Solver, modelname: ModelName
) -> int:
    if isinstance(modelname, MIPModelName):
        return 1
    if solver.name == SolverName.GUROBIQUBOSOLVER:
        return 1
    return int(library.get("num_reruns_qubo", 1))


def _expected_gurobi_log_path(path_solutions: str, model) -> str:
    return f"{path_solutions}/PID_{model.problem_instance_id}-MID_{model.model_instance_id}_GurobiLog"


def _resolve_model_variant(
    requested_model: ModelName | ModelVariant,
    library_variants: list[ModelVariant],
) -> ModelVariant:
    if isinstance(requested_model, ModelVariant):
        matching_variants = [
            variant
            for variant in library_variants
            if variant.title == requested_model.title
        ]
        if not matching_variants:
            raise ValueError(
                f"Model variant {requested_model.title!r} is not present in the library."
            )
        variant = matching_variants[0]
        if variant.model_name != requested_model.model_name:
            raise ValueError(
                f"Model variant {requested_model.title!r} does not match the "
                f"library model type {variant.model_name.value}."
            )
        return variant

    if not isinstance(requested_model, ModelName):
        raise TypeError(
            "Benchmark model selections must be ModelName or ModelVariant values."
        )

    matching_variants = [
        variant for variant in library_variants if variant.model_name == requested_model
    ]
    if not matching_variants:
        raise ValueError(
            f"Model {requested_model.value!r} is not present in the library."
        )
    if len(matching_variants) > 1:
        raise ValueError(
            f"Model {requested_model.value!r} has multiple variants in the library; "
            "pass a ModelVariant to select one."
        )
    return matching_variants[0]


def run_benchmark_on_library(
    problem_name: ProblemName,
    library_name: str,
    solver_model_list: Sequence[tuple[Solver, ModelName | ModelVariant]],
    overwrite: bool = False,
    hard_overwrite: bool = False,
    interactive: bool = True,
    on_log=None,
    on_progress=None,
    instance_keys: list[str] | None = None,
) -> None:
    """Run a benchmark on a problem library and a list of solvers.

    Parameters
    ----------
    problem_name : ProblemName
        The (Enum) Name of the problem to be benchmarked.
    library_name : str
        The name of the library-folder, saved in data/usecases/<usecase>/Instances
    solver_model_list : Sequence[tuple[Solver, ModelName | ModelVariant]]
        Solver/model pairs. Use ModelVariant when selecting a named model configuration.
    instance_keys : list[str] | None
        Optional subset of library instance keys to benchmark.
    """

    def _log(msg: str) -> None:
        print(msg)
        if on_log is not None:
            try:
                on_log(str(msg) + "\n" if not str(msg).endswith("\n") else str(msg))
            except Exception:
                pass

    def _progress(done: int, total: int, msg: str = "") -> None:
        if on_progress is not None:
            try:
                on_progress(int(done), int(total), str(msg))
            except Exception:
                pass

    path_library = (
        f"qubo_library/data/usecases/{problem_name.value}/Instances/{library_name}"
    )
    path_solutions = (
        f"qubo_library/data/usecases/{problem_name.value}/Solutions/{library_name}"
    )

    assert os.path.exists(path_library), f"Library path {path_library} not existing."

    if not os.path.exists(path_solutions):
        os.makedirs(path_solutions, exist_ok=True)
        print(f"Created Solutions folder for library in {path_solutions}.")

    with open(f"{path_library}/{problem_name.value}_library.json", "r") as file:
        library = json.load(file)
        file.close()
    with open(f"{path_library}/{problem_name.value}_checklist.json", "r") as file:
        checklist = json.load(file)
        file.close()

    selected_instance_keys = (
        list(library["instance_ids"]) if instance_keys is None else list(instance_keys)
    )
    unknown_instance_keys = set(selected_instance_keys) - set(library["instance_ids"])
    if unknown_instance_keys:
        raise ValueError(
            f"Instance keys not found in library {library_name}: "
            f"{sorted(unknown_instance_keys)}"
        )

    if hard_overwrite:
        _log(
            "Hard overwrite enabled: cleaning solution artifacts and resetting checklist..."
        )
        if os.path.exists(path_solutions):
            for entry in os.listdir(path_solutions):
                entry_path = os.path.join(path_solutions, entry)
                if os.path.isfile(entry_path):
                    os.remove(entry_path)
                elif os.path.isdir(entry_path):
                    shutil.rmtree(entry_path)
        for instance_key in checklist:
            checklist[instance_key]["solver_model_combinations_done"] = {}
        with open(
            f"{path_library}/{problem_name.value}_checklist.json", "w"
        ) as outfile:
            json.dump(checklist, outfile, indent=4)

    library_model_variants = model_variants_from_library(library)

    if f"{problem_name.value}_solver_model_pairs.json" not in os.listdir(
        path_solutions
    ):
        with open(
            f"{path_solutions}/{problem_name.value}_solver_model_pairs.json", "w+"
        ) as file:
            json.dump({}, file)
        solver_model_json = {}
    else:
        with open(
            f"{path_solutions}/{problem_name.value}_solver_model_pairs.json", "r"
        ) as file:
            solver_model_json = json.load(file)
            file.close()

    normalized_solver_model_list = []
    for solver, requested_model in solver_model_list:
        variant = _resolve_model_variant(requested_model, library_model_variants)
        pair_key = str((solver.title, variant.title))
        existing_pair = solver_model_json.get(pair_key)
        if (
            existing_pair is not None
            and existing_pair.get("model", variant.model_name.value)
            != variant.model_name.value
        ):
            raise ValueError(
                f"Stored solver/model pair {pair_key} points to a different model type."
            )
        solver_model_json.setdefault(
            pair_key,
            {
                "solver": solver.name.value,
                "solver_parameters": solver.params,
                "model": variant.model_name.value,
                "model_title": variant.title,
            },
        )
        normalized_solver_model_list.append((solver, variant))

    with open(
        f"{path_solutions}/{problem_name.value}_solver_model_pairs.json", "w"
    ) as file:
        json.dump(solver_model_json, file, indent=4)
        file.close()

    _log("\n--------------------------------------------------- ")
    _log(f"Running {problem_name.value} Benchmark.")
    _log(f"Total of {len(selected_instance_keys)} problems. ")
    _log(
        "Solver Model Pairs: "
        f"{[(solver.title, variant.title) for solver, variant in normalized_solver_model_list]} "
    )
    _log(f"{library['num_reruns_qubo']} reruns of QUBOs.")
    _log(
        "Deterministic Gurobi MIP/QUBO runs are capped at 1; probabilistic solvers use num_reruns_qubo."
    )
    _log(f"Overwrite: {overwrite}")
    _log(f"Hard overwrite: {hard_overwrite}")
    _log("--------------------------------------------------- \n")
    if interactive:
        input("------    Press Enter to start Benchmark   ------- \n")

    # best-effort total run estimate (ignores skip due to existing solutions)
    total_runs_est = 0
    for solver, variant in normalized_solver_model_list:
        total_runs_est += _get_solver_model_reruns(library, solver, variant.model_name)
    total_runs_est *= len(selected_instance_keys)
    done_runs = 0
    _progress(done_runs, total_runs_est, "")
    num_instance = 1
    for key in selected_instance_keys:

        _log(
            f"\n #--------- Running instance number {num_instance} of {len(selected_instance_keys)} ---------#\n"
        )

        problem_filename = library["instance_ids"][key]["problem_filename"]

        instance_model_filenames = library["instance_ids"][key].get(
            "model_filenames", {}
        )
        available_model_variants = [
            variant
            for variant in library_model_variants
            if variant.title in instance_model_filenames
        ]
        if not available_model_variants:
            raise ValueError(f"No exported model variants found for instance {key}.")

        for variant in available_model_variants:
            model_filename = instance_model_filenames[variant.title]
            assert os.path.exists(
                f"{path_library}/{model_filename}.json"
            ), f"Model file {model_filename}.json not found in library path {path_library}."

        models = {}
        for variant in available_model_variants:
            model_filename = instance_model_filenames[variant.title]
            assert os.path.exists(
                f"{path_library}/{model_filename}.json"
            ), f"Model file {model_filename}.json not found in library path {path_library}."
            model = import_model(
                problem_path=path_library,
                problem_filename=problem_filename,
                model_path=path_library,
                model_filename=model_filename,
            )
            models[variant.title] = model

        for solver, variant in normalized_solver_model_list:

            # Check feasibility of combination (validate_selection raises on invalid pairs)
            try:
                validate_selection(
                    problem=problem_name,
                    model=variant.model_name,
                    solver=solver.name,
                )
            except ValueError as exc:
                _log(
                    f"Skipping invalid combination of {problem_name.value} with "
                    f"{solver.title} and {variant.title}: {exc}"
                )
                continue
            solver_title = solver.title
            pair_key = str((solver.title, variant.title))
            pair_reruns = _get_solver_model_reruns(library, solver, variant.model_name)
            runs_done = 0
            log_backfill_only = False
            model = models.get(variant.title)

            if (
                pair_key in checklist[key]["solver_model_combinations_done"]
                and not overwrite
            ):
                runs_done = len(
                    checklist[key]["solver_model_combinations_done"][pair_key]
                )
                if runs_done >= pair_reruns:
                    if (
                        solver.name
                        in (SolverName.GUROBISOLVER, SolverName.GUROBIQUBOSOLVER)
                        and model is not None
                    ):
                        expected_log_path = _expected_gurobi_log_path(
                            path_solutions, model
                        )
                        if not os.path.exists(expected_log_path):
                            _log(
                                f"Instance {key} already has solution files for {solver_title}, but the Gurobi log is missing. "
                                "Re-running once to backfill the log artifact."
                            )
                            log_backfill_only = True
                        else:
                            _log(
                                f"Instance {key} already computed {pair_reruns} times with {solver_title}."
                            )
                            continue
                    else:
                        _log(
                            f"Instance {key} already computed {pair_reruns} times with {solver_title}."
                        )
                        continue
            else:
                checklist[key]["solver_model_combinations_done"].update({pair_key: []})
            total_runs = 1 if log_backfill_only else pair_reruns - runs_done

            _log("\n")

            for r in range(total_runs):
                run_label = f"Run {r+1} of {total_runs}"
                if log_backfill_only:
                    run_label += " (log backfill)"
                _log(
                    f"Solving instance number {num_instance} with {solver_title} | {run_label}..."
                )
                if model is None:
                    _log(
                        f"Skipping {solver_title} on {variant.title}: model not "
                        f"present in library {library_name}."
                    )
                    break
                solver.solve(model)
                if not log_backfill_only:
                    model_variant_suffix = variant.filename_suffix
                    filename = solver.dump_last_solution(
                        path=path_solutions,
                        filename=(
                            f"PID_{model.problem_instance_id}-MID_{model.model_instance_id}"
                            f"{model_variant_suffix}_{solver_title}_sol_{r+runs_done}"
                        ),
                        number=r + runs_done,
                    )
                    checklist[key]["solver_model_combinations_done"][pair_key].append(
                        filename
                    )
                    with open(
                        f"{path_library}/{problem_name.value}_checklist.json", "w"
                    ) as outfile:
                        json.dump(checklist, outfile, indent=4)

                done_runs += 1
                _progress(done_runs, total_runs_est, "")

                if (
                    solver.name == SolverName.GUROBISOLVER
                    or solver.name == SolverName.GUROBIQUBOSOLVER
                ):

                    shutil.copyfile(
                        f"qubo_library/solve/mip/temp/PID_{model.problem_instance_id}-MID_{model.model_instance_id}_GurobiLog",
                        f"{path_solutions}/PID_{model.problem_instance_id}-MID_{model.model_instance_id}_GurobiLog",
                    )
                solver.reset()
            # compute solution and dump

        num_instance += 1
