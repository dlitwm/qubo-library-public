"""Max-Cut case study runner.

Generates a compact Max-Cut instance library and benchmarks:
- Gurobi on the native Max-Cut MIP formulation
- Gurobi on the Max-Cut QUBO formulation
- Simulated Annealing on the Max-Cut QUBO formulation
- optionally D-Wave Quantum on the Max-Cut QUBO formulation

The study uses problem-specific cut value as the primary metric and reuses the
standard library, benchmark, and visualization infrastructure.

Run from repo root with the project environment activated:
  python scripts/max_cut_study_advantage6.py
"""

from __future__ import annotations

import ast
import json
import math
import os
import random
from collections import defaultdict
from statistics import mean, median

import numpy as np
from qubo_library.benchmark.benchmark import run_benchmark_on_library
from qubo_library.benchmark.instance_generator import (
    generate_complete_weighted_maxcut_instance,
)
from qubo_library.benchmark.library_generator import (
    append_to_library,
    generate_and_dump_library,
)
from qubo_library.enums.modelnames import MIPModelName, QUBOModelName
from qubo_library.enums.problemnames import ProblemName
from qubo_library.enums.solvernames import SolverName
from qubo_library.interface.library_import import read_library_return_solutions
from qubo_library.solve.mip_solvers.gurobi_solver import GurobiSolver
from qubo_library.solve.qubo_solvers.dwave_quantum_solver import DWaveQuantumSolver
from qubo_library.solve.qubo_solvers.gurobi_qubo_solver import GurobiQUBOSolver
from qubo_library.solve.qubo_solvers.simulated_annealing_solver import (
    SimulatedAnnealingSolver,
)
from qubo_library.visualize.visualize import visualize_library_results

PROBLEM_NAME = ProblemName.MAXIMUMCUTPROBLEM
INSTANCE_SEED_BASE = 42
TARGET_TTS_CONFIDENCE = 0.99


def _solver_model_label(solver, model_name: str) -> str | None:
    pair_labels = {
        (SolverName.GUROBISOLVER, MIPModelName.MAXIMUMCUTMIP.value): "(GRB, MCMIP)",
        (
            SolverName.GUROBIQUBOSOLVER,
            QUBOModelName.MAXIMUMCUTQUBO.value,
        ): "(GRBQ, MCQUBO)",
        (
            SolverName.SIMULATEDANNEALINGSOLVER,
            QUBOModelName.MAXIMUMCUTQUBO.value,
        ): "(SA, MCQUBO)",
        (
            SolverName.DWAVEQUANTUMSOLVER,
            QUBOModelName.MAXIMUMCUTQUBO.value,
        ): "(DW, MCQUBO)",
    }
    return pair_labels.get((solver.name, model_name))


def _instance_seed(n: int, instance_index: int) -> int:
    return INSTANCE_SEED_BASE + (n * 1000) + instance_index


def _estimate_call_level_tts(
    successful_calls: int,
    total_calls: int,
    call_wallclock_times: list[float],
    qpu_access_times: list[float],
) -> dict:
    if total_calls <= 0:
        return {
            "success_probability": None,
            "calls_to_target_confidence": None,
            "wallclock_seconds": None,
            "qpu_access_seconds": None,
        }

    success_probability = successful_calls / total_calls
    if success_probability <= 0:
        calls_to_target = None
    elif success_probability >= 1:
        calls_to_target = 1
    else:
        calls_to_target = math.ceil(
            math.log1p(-TARGET_TTS_CONFIDENCE) / math.log1p(-success_probability)
        )

    return {
        "success_probability": success_probability,
        "calls_to_target_confidence": calls_to_target,
        "wallclock_seconds": (
            median(call_wallclock_times) * calls_to_target
            if calls_to_target is not None and call_wallclock_times
            else None
        ),
        "qpu_access_seconds": (
            median(qpu_access_times) * calls_to_target
            if calls_to_target is not None and qpu_access_times
            else None
        ),
    }


def _percentile(values: list[float], percentile: int) -> float | None:
    return float(np.percentile(values, percentile)) if values else None


def _build_library_config() -> dict:
    sizes = list(range(50, 161, 10))
    num_problems_per_size = 15
    num_reruns_qubo = 10

    scheme = "lognormal_iid"  # Alternatives: "frustrated_triangles", "circulant_two_level", "bimodal_iid", "hierarchical"
    wmin, wmax = 0.0, 1.0
    sigma = 2.0
    quantile_clip = 0.995
    instances = {}
    for n in sizes:
        for j in range(num_problems_per_size):
            seed = _instance_seed(n, j)
            instances[str((n, j))] = {
                "model_parameters": generate_complete_weighted_maxcut_instance(
                    n=n,
                    scheme=scheme,
                    wmin=wmin,
                    wmax=wmax,
                    seed=seed,
                    sigma=sigma,
                    quantile_clip=quantile_clip,
                    # levels=5, decay=0.7, jitter=0.02  # for scheme="hierarchical"
                ),
                "penalty_factors": [],
            }
    return {
        "problem_name": PROBLEM_NAME,
        "model_names": [QUBOModelName.MAXIMUMCUTQUBO, MIPModelName.MAXIMUMCUTMIP],
        "N": sizes,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": len(instances),
        "num_reruns_qubo": num_reruns_qubo,
        "instance_seed_base": INSTANCE_SEED_BASE,
        "seed_formula": "INSTANCE_SEED_BASE + (n * 1000) + instance_index",
        "instance_family": f"complete_{scheme}",
        "weight_floor": wmin,
        "weight_ceiling": wmax,
        "weight_normalization": "lognormal_iid clipped at quantile_clip and normalized to (0,1]",
        "lognormal_sigma": sigma,
        "quantile_clip": quantile_clip,
        "instances": instances,
    }


def _ensure_library(library_number: int, library: dict) -> str:
    problem_dir = f"qubo_library/data/usecases/{PROBLEM_NAME.value}"
    library_dir = f"Library_{library_number}"
    instance_dir = f"{problem_dir}/Instances/{library_dir}"
    if not os.path.isdir(instance_dir):
        generate_and_dump_library(library=library, library_number=library_number)
    else:
        append_to_library(library=library, library_number=library_number)
    return library_dir


def _pair_key(solver_title: str, model_name: str) -> str:
    return str((solver_title, model_name))


def _write_summary(
    library: dict,
    library_number: int,
    solver_model_list: list[tuple],
    solutions_dir: str,
) -> tuple[dict, dict]:
    solutions, information = read_library_return_solutions(PROBLEM_NAME, library_number)
    pair_to_label = {
        _pair_key(solver.title, model.value): _solver_model_label(solver, model.value)
        for solver, model in solver_model_list
        if _solver_model_label(solver, model.value) is not None
    }
    labels = [
        label
        for solver, model in solver_model_list
        if (label := _solver_model_label(solver, model.value)) is not None
    ]
    gurobi_mip_pair = next(
        (
            _pair_key(solver.title, model.value)
            for solver, model in solver_model_list
            if solver.name == SolverName.GUROBISOLVER
            and model == MIPModelName.MAXIMUMCUTMIP
        ),
        None,
    )
    target_pairs = [
        (
            _pair_key(solver.title, model.value),
            _solver_model_label(solver, model.value),
            solver.name == SolverName.DWAVEQUANTUMSOLVER,
        )
        for solver, model in solver_model_list
        if solver.name
        in (SolverName.SIMULATEDANNEALINGSOLVER, SolverName.DWAVEQUANTUMSOLVER)
        and model == QUBOModelName.MAXIMUMCUTQUBO
        and _solver_model_label(solver, model.value) is not None
    ]

    runtime_by_n_label: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    runtime_by_instance_n_label: dict[int, dict[str, dict[str, list[float]]]] = (
        defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    )
    cut_by_n_label: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    cut_per_possible_edge_by_n_label: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    approximation_ratio_by_n_label: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    relative_gap_pct_by_n_label: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    feasible_by_n_label: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    qpu_by_n_label: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    qpu_by_instance_n_label: dict[int, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    tts_by_n_label: dict[int, dict[str, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )

    best_observed_by_instance: dict[str, float | None] = {}
    for instance_key, payload in solutions.items():
        best_observed_value = None
        for pair, entry in payload.items():
            if pair == "problem_id":
                continue
            label = pair_to_label.get(pair)
            if label is None:
                continue
            for cut_value in entry.get("problem_values", {}).values():
                if cut_value is None:
                    continue
                cut_value_float = float(cut_value)
                if best_observed_value is None or cut_value_float > best_observed_value:
                    best_observed_value = cut_value_float
        best_observed_by_instance[instance_key] = best_observed_value

    for instance_key, payload in solutions.items():
        n_val = int(instance_key.split(",")[0].split("(")[1])
        best_observed_value = best_observed_by_instance.get(instance_key)
        num_possible_undirected_edges = n_val * (n_val - 1) // 2
        for pair, entry in payload.items():
            if pair == "problem_id":
                continue
            label = pair_to_label.get(pair)
            if label is None:
                continue

            for index in entry.get("runtimes", {}):
                runtime = entry["runtimes"].get(index)
                cut_value = entry.get("problem_values", {}).get(index)
                feasible = entry.get("feasible", {}).get(index)
                qpu_access = entry.get("qpu_access_times", {}).get(index)

                if runtime is not None:
                    runtime_by_n_label[n_val][label].append(float(runtime))
                    runtime_by_instance_n_label[n_val][label][instance_key].append(
                        float(runtime)
                    )
                if cut_value is not None:
                    cut_value_float = float(cut_value)
                    cut_by_n_label[n_val][label].append(cut_value_float)
                    if num_possible_undirected_edges > 0:
                        cut_per_possible_edge_by_n_label[n_val][label].append(
                            cut_value_float / num_possible_undirected_edges
                        )
                    if best_observed_value is not None and best_observed_value > 0:
                        approximation_ratio_by_n_label[n_val][label].append(
                            cut_value_float / best_observed_value
                        )
                        relative_gap_pct_by_n_label[n_val][label].append(
                            100.0
                            * (best_observed_value - cut_value_float)
                            / best_observed_value
                        )
                if feasible is not None:
                    feasible_by_n_label[n_val][label].append(1.0 if feasible else 0.0)
                if qpu_access is not None and qpu_access > 0:
                    qpu_by_n_label[n_val][label].append(float(qpu_access))
                    qpu_by_instance_n_label[n_val][label][instance_key].append(
                        float(qpu_access)
                    )

    if gurobi_mip_pair is not None:
        for instance_key, payload in solutions.items():
            n_val = int(instance_key.split(",")[0].split("(")[1])
            mip_values = payload.get(gurobi_mip_pair, {}).get("problem_values", {})
            reference_values = [
                float(value) for value in mip_values.values() if value is not None
            ]
            if not reference_values:
                continue
            reference_target = max(reference_values)

            for pair, label, is_dwave in target_pairs:
                entry = payload.get(pair)
                if entry is None:
                    continue
                runtimes = entry.get("runtimes", {})
                run_indices = list(runtimes)
                if not run_indices:
                    continue

                problem_values = entry.get("problem_values", {})
                feasible = entry.get("feasible", {})
                successful_calls = sum(
                    1
                    for index in run_indices
                    if problem_values.get(index) is not None
                    and feasible.get(index, False)
                    and float(problem_values[index])
                    >= reference_target - 1e-9 * max(1.0, abs(reference_target))
                )
                call_wallclock_times = [
                    float(runtimes[index])
                    for index in run_indices
                    if runtimes[index] is not None
                ]
                qpu_access_times = (
                    [
                        float(entry["qpu_access_times"][index])
                        for index in run_indices
                        if entry.get("qpu_access_times", {}).get(index) is not None
                        and entry["qpu_access_times"][index] > 0
                    ]
                    if is_dwave
                    else []
                )
                tts_by_n_label[n_val][label].append(
                    _estimate_call_level_tts(
                        successful_calls,
                        len(run_indices),
                        call_wallclock_times,
                        qpu_access_times,
                    )
                )

    summary = {
        "problem": PROBLEM_NAME.value,
        "library_number": library_number,
        "N": library["N"],
        "num_instances": library["num_instances"],
        "num_problems_per_size": library["num_problems_per_size"],
        "num_reruns_qubo": library["num_reruns_qubo"],
        "target_tts_confidence": TARGET_TTS_CONFIDENCE,
        "solver_run_policy": {
            "gurobi_mip_runs_per_instance": 1,
            "gurobi_qubo_runs_per_instance": 1,
            "probabilistic_runs_per_instance": library["num_reruns_qubo"],
        },
        "instance_seed_base": library.get("instance_seed_base"),
        "seed_formula": library.get("seed_formula"),
        "instance_family": library.get("instance_family"),
        "sparsity_zero_probability": library.get("sparsity_zero_probability"),
        "weight_floor": library.get("weight_floor"),
        "weight_ceiling": library.get("weight_ceiling"),
        "weight_normalization": library.get("weight_normalization"),
        "metric_note": {
            "primary": "problem_value / cut_value",
            "reason": "All compared formulations are evaluated by their Max-Cut problem value.",
            "normalized_secondary": {
                "cut_value_per_possible_edge": "problem_value / (n * (n - 1) / 2)",
                "approximation_ratio_to_best_observed": "problem_value / best_observed_problem_value_for_same_instance",
                "relative_gap_to_best_observed_pct": "100 * (best_observed_problem_value_for_same_instance - problem_value) / best_observed_problem_value_for_same_instance",
            },
            "timing": {
                "runtime": (
                    "Solver-call wallclock. For D-Wave it includes embedding-cache "
                    "work, the sampling call, and post-processing/error correction."
                ),
                "runtime_instance_summary": (
                    "Per-instance medians across repeats; percentiles are then "
                    "computed across instances."
                ),
                "qpu_access_time": (
                    "Service-reported QPU access time in seconds; reported separately "
                    "from solver-call wallclock."
                ),
                "time_to_target": (
                    "Call-level 99% TTS to reach or exceed the same-instance Gurobi "
                    "MIP incumbent. One call is one configured 1000-read execution; "
                    "this is not per-read TTS."
                ),
                "gurobi_solution_quality": (
                    "Per-run solver status, incumbent, bound, and gap are stored "
                    "where the solver exposes them."
                ),
            },
        },
        "results": {},
    }

    for n_val in library["N"]:
        summary["results"][str(n_val)] = {}
        for label in labels:
            runtimes = runtime_by_n_label.get(n_val, {}).get(label, [])
            runtime_instance_medians = [
                median(instance_runtimes)
                for instance_runtimes in runtime_by_instance_n_label.get(n_val, {})
                .get(label, {})
                .values()
                if instance_runtimes
            ]
            cut_values = cut_by_n_label.get(n_val, {}).get(label, [])
            cut_values_per_possible_edge = cut_per_possible_edge_by_n_label.get(
                n_val, {}
            ).get(label, [])
            approximation_ratios = approximation_ratio_by_n_label.get(n_val, {}).get(
                label, []
            )
            relative_gaps_pct = relative_gap_pct_by_n_label.get(n_val, {}).get(
                label, []
            )
            feasible = feasible_by_n_label.get(n_val, {}).get(label, [])
            qpu_access = qpu_by_n_label.get(n_val, {}).get(label, [])
            qpu_instance_medians = [
                median(instance_times)
                for instance_times in qpu_by_instance_n_label.get(n_val, {})
                .get(label, {})
                .values()
                if instance_times
            ]
            target_tts = tts_by_n_label.get(n_val, {}).get(label, [])
            target_success_probabilities = [
                row["success_probability"]
                for row in target_tts
                if row["success_probability"] is not None
            ]
            target_wallclock_tts = [
                row["wallclock_seconds"]
                for row in target_tts
                if row["wallclock_seconds"] is not None
            ]
            target_qpu_tts = [
                row["qpu_access_seconds"]
                for row in target_tts
                if row["qpu_access_seconds"] is not None
            ]
            summary["results"][str(n_val)][label] = {
                "runtime_mean": mean(runtimes) if runtimes else None,
                "runtime_median": median(runtimes) if runtimes else None,
                "runtime_p25": _percentile(runtimes, 25),
                "runtime_p75": _percentile(runtimes, 75),
                "runtime_per_instance_median_median": (
                    median(runtime_instance_medians)
                    if runtime_instance_medians
                    else None
                ),
                "runtime_per_instance_median_p25": _percentile(
                    runtime_instance_medians, 25
                ),
                "runtime_per_instance_median_p75": _percentile(
                    runtime_instance_medians, 75
                ),
                "cut_value_mean": mean(cut_values) if cut_values else None,
                "cut_value_median": median(cut_values) if cut_values else None,
                "cut_value_p25": _percentile(cut_values, 25),
                "cut_value_p75": _percentile(cut_values, 75),
                "cut_value_best": max(cut_values) if cut_values else None,
                "cut_value_per_possible_edge_mean": (
                    mean(cut_values_per_possible_edge)
                    if cut_values_per_possible_edge
                    else None
                ),
                "cut_value_per_possible_edge_best": (
                    max(cut_values_per_possible_edge)
                    if cut_values_per_possible_edge
                    else None
                ),
                "approximation_ratio_to_best_observed_mean": (
                    mean(approximation_ratios) if approximation_ratios else None
                ),
                "approximation_ratio_to_best_observed_best": (
                    max(approximation_ratios) if approximation_ratios else None
                ),
                "relative_gap_to_best_observed_mean_pct": (
                    mean(relative_gaps_pct) if relative_gaps_pct else None
                ),
                "relative_gap_to_best_observed_min_pct": (
                    min(relative_gaps_pct) if relative_gaps_pct else None
                ),
                "feasibility_rate": mean(feasible) if feasible else None,
                "qpu_access_time_mean": mean(qpu_access) if qpu_access else None,
                "qpu_access_time_median": median(qpu_access) if qpu_access else None,
                "qpu_access_time_p25": _percentile(qpu_access, 25),
                "qpu_access_time_p75": _percentile(qpu_access, 75),
                "qpu_access_per_instance_median_median": (
                    median(qpu_instance_medians) if qpu_instance_medians else None
                ),
                "qpu_access_per_instance_median_p25": _percentile(
                    qpu_instance_medians, 25
                ),
                "qpu_access_per_instance_median_p75": _percentile(
                    qpu_instance_medians, 75
                ),
                "target_success_probability_mean": (
                    mean(target_success_probabilities)
                    if target_success_probabilities
                    else None
                ),
                "target_tts99_wallclock_seconds_median": (
                    median(target_wallclock_tts) if target_wallclock_tts else None
                ),
                "target_tts99_qpu_access_seconds_median": (
                    median(target_qpu_tts) if target_qpu_tts else None
                ),
                "num_instances_with_reference_target": len(target_tts),
                "num_instances_reaching_target": sum(
                    probability > 0 for probability in target_success_probabilities
                ),
                "num_runs": len(feasible),
            }

    with open(
        os.path.join(solutions_dir, "case_study_summary.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)
    return solutions, information


def _write_visualizations(
    library_number: int,
    solver_model_list: list[tuple],
    loaded_results: tuple[dict, dict] | None = None,
) -> None:
    styles = {
        "(GRB, MCMIP)": ("#E69F00", "o"),
        "(GRBQ, MCQUBO)": ("#BB561B", "s"),
        "(SA, MCQUBO)": ("#0072B2", "^"),
        "(DW, MCQUBO)": ("#CC79A7", "D"),
    }
    pair_keys = {
        _pair_key(solver.title, model.value): _solver_model_label(solver, model.value)
        for solver, model in solver_model_list
        if _solver_model_label(solver, model.value) is not None
    }
    pair_keys = dict(
        sorted(pair_keys.items(), key=lambda item: list(styles).index(item[1]))
    )
    if loaded_results is None:
        loaded_results = read_library_return_solutions(PROBLEM_NAME, library_number)
    solutions, information = loaded_results
    pair_order = {pair: index for index, pair in enumerate(pair_keys)}
    loaded_results = (
        solutions,
        {
            **information,
            "solver_model_combinations": sorted(
                information["solver_model_combinations"],
                key=lambda pair: pair_order.get(pair, len(pair_order)),
            ),
        },
    )
    file_formats = ["png", "pdf", "eps"]
    label_map = {pair: label for pair, label in pair_keys.items()}

    s = 64
    title_font_size = 30
    legend_font_size = 25
    x_label_font_size = 25
    y_label_font_size = 25
    x_tick_font_size = 25
    axis_options = {
        "instance_group_by": lambda key: ast.literal_eval(key)[0],
        "xlabel": "number of nodes",
        "dpi": 200,
        "loaded_results": loaded_results,
        "colormap": {pair: styles[label][0] for pair, label in pair_keys.items()},
        "marker_map": {pair: styles[label][1] for pair, label in pair_keys.items()},
    }
    visualize_library_results(
        PROBLEM_NAME,
        library_number,
        y={pair: "runtimes" for pair in pair_keys},
        save_figure=True,
        show_figure=False,
        filename="case_study_runtime_maxcut.png",
        file_formats=file_formats,
        s=s,
        label_map=label_map,
        title="Maximum Cut benchmark | runtime",
        ylabel="runtime (s)",
        y_scale="log",
        separator_line_width=1.5,
        show_horizontal_grid=False,
        legend_position="upper_left",
        title_font_size=title_font_size,
        legend_font_size=legend_font_size,
        x_label_font_size=x_label_font_size,
        y_label_font_size=y_label_font_size,
        x_tick_font_size=x_tick_font_size,
        **axis_options,
    )
    visualize_library_results(
        PROBLEM_NAME,
        library_number,
        y={pair: "problem_values" for pair in pair_keys},
        save_figure=True,
        show_figure=False,
        filename="case_study_objective_maxcut.png",
        file_formats=file_formats,
        s=s,
        connect_points=True,
        label_map=label_map,
        title="Maximum Cut benchmark | cut value",
        ylabel="cut value",
        show_horizontal_grid=False,
        legend_position="upper_left",
        separator_line_width=1.5,
        title_font_size=title_font_size,
        legend_font_size=legend_font_size,
        x_label_font_size=x_label_font_size,
        y_label_font_size=y_label_font_size,
        x_tick_font_size=x_tick_font_size,
        compact_y_ticks=True,
        **axis_options,
    )
    visualize_library_results(
        PROBLEM_NAME,
        library_number,
        y={pair: "problem_values" for pair in pair_keys},
        save_figure=True,
        show_figure=False,
        filename="case_study_relative_cut_maxcut.png",
        file_formats=file_formats,
        s=s,
        connect_points=True,
        relative_to_best=True,
        label_map=label_map,
        title="Maximum Cut benchmark | relative cut value",
        ylabel="cut value / best observed cut (%)",
        show_horizontal_grid=False,
        legend_position="lower_left",
        separator_line_width=1.5,
        title_font_size=title_font_size,
        legend_font_size=legend_font_size,
        x_label_font_size=x_label_font_size,
        y_label_font_size=y_label_font_size,
        x_tick_font_size=x_tick_font_size,
        **axis_options,
    )

    gurobi_qubo_pair = next(
        (
            _pair_key(solver.title, model.value)
            for solver, model in solver_model_list
            if solver.name == SolverName.GUROBIQUBOSOLVER
            and model == QUBOModelName.MAXIMUMCUTQUBO
        ),
        None,
    )
    gurobi_mip_pair = next(
        (
            _pair_key(solver.title, model.value)
            for solver, model in solver_model_list
            if solver.name == SolverName.GUROBISOLVER
            and model == MIPModelName.MAXIMUMCUTMIP
        ),
        None,
    )
    dwave_pair = next(
        (
            _pair_key(solver.title, model.value)
            for solver, model in solver_model_list
            if solver.name == SolverName.DWAVEQUANTUMSOLVER
            and model == QUBOModelName.MAXIMUMCUTQUBO
        ),
        None,
    )

    if dwave_pair is not None and (
        gurobi_mip_pair is not None or gurobi_qubo_pair is not None
    ):
        comparison_y = {dwave_pair: "qpu_access_times"}
        comparison_label_map = {
            dwave_pair: f"{label_map[dwave_pair]} access time",
        }

        if gurobi_mip_pair is not None:
            comparison_y[gurobi_mip_pair] = f"@{dwave_pair}"
            comparison_label_map[gurobi_mip_pair] = (
                f"{label_map[gurobi_mip_pair]} @ {label_map[dwave_pair]}"
            )

        if gurobi_qubo_pair is not None:
            comparison_y[gurobi_qubo_pair] = f"@{dwave_pair}"
            comparison_label_map[gurobi_qubo_pair] = (
                f"{label_map[gurobi_qubo_pair]} @ {label_map[dwave_pair]}"
            )

        visualize_library_results(
            PROBLEM_NAME,
            library_number,
            y=comparison_y,
            save_figure=True,
            show_figure=False,
            filename="case_study_dwave_access_vs_classical_maxcut.png",
            file_formats=file_formats,
            s=36,
            label_map=comparison_label_map,
            title="Maximum Cut benchmark | D-Wave access vs classical time-to-target",
            ylabel="time (s); unreached targets omitted",
            separator_line_width=1.5,
            show_horizontal_grid=False,
            legend_position="upper_left",
            title_font_size=title_font_size,
            legend_font_size=legend_font_size,
            x_label_font_size=x_label_font_size,
            y_label_font_size=y_label_font_size,
            x_tick_font_size=x_tick_font_size,
            **axis_options,
        )

    if any(
        solver.name == SolverName.DWAVEQUANTUMSOLVER
        for solver, _model in solver_model_list
    ):
        visualize_library_results(
            PROBLEM_NAME,
            library_number,
            y={
                _pair_key(solver.title, model.value): (
                    "qpu_access_times"
                    if solver.name == SolverName.DWAVEQUANTUMSOLVER
                    else "runtimes"
                )
                for solver, model in solver_model_list
                if _solver_model_label(solver, model.value) is not None
            },
            save_figure=True,
            show_figure=False,
            filename="case_study_qpu_access_maxcut.png",
            file_formats=file_formats,
            s=s,
            label_map=label_map,
            title="Maximum Cut benchmark | runtime and QPU access",
            ylabel="time (s)",
            y_scale="log",
            show_horizontal_grid=False,
            legend_position="upper_left",
            separator_line_width=1.5,
            title_font_size=title_font_size,
            legend_font_size=legend_font_size,
            x_label_font_size=x_label_font_size,
            y_label_font_size=y_label_font_size,
            x_tick_font_size=x_tick_font_size,
            **axis_options,
        )


def main(
    dwave_sampler_name: str = "Advantage2_system1",
    dwave_chain_strength_factor: float = 1.25,
    dwave_embedding_cache_name: str = "max_cut_study",
) -> None:
    random.seed(42)
    np.random.seed(42)

    library_number = 10027
    include_dwave_quantum = True

    gurobi_time_limit_s = 60
    gurobi_qubo_time_limit_s = 60
    sa_num_reads = 1000
    sa_num_sweeps = 50
    dwave_num_reads = 1000
    dwave_title = f"DWave_Quantum_CS_{dwave_chain_strength_factor:g}x".replace(".", "_")
    dwave_embedding_cache_dir = os.path.join(
        "qubo_library", "data", "embedding_cache", dwave_embedding_cache_name
    )

    library = _build_library_config()
    library_dir = _ensure_library(library_number=library_number, library=library)

    problem_dir = f"qubo_library/data/usecases/{PROBLEM_NAME.value}"
    solutions_dir = os.path.join(problem_dir, "Solutions", library_dir)

    gurobi_mip = GurobiSolver(time_limit=gurobi_time_limit_s, title="Gurobi_MIP")
    gurobi_qubo = GurobiQUBOSolver(
        time_limit=gurobi_qubo_time_limit_s, convex=False, title="Gurobi_QUBO"
    )
    simulated_annealing = SimulatedAnnealingSolver(
        num_reads=sa_num_reads,
        num_sweeps=sa_num_sweeps,
        title="Simulated_Annealing",
    )

    solver_model_list = [
        (gurobi_mip, MIPModelName.MAXIMUMCUTMIP),
        (gurobi_qubo, QUBOModelName.MAXIMUMCUTQUBO),
        (simulated_annealing, QUBOModelName.MAXIMUMCUTQUBO),
    ]

    if include_dwave_quantum:
        dwave_quantum = DWaveQuantumSolver(
            num_reads=dwave_num_reads,
            sampler_name=dwave_sampler_name,
            chain_strength_factor=dwave_chain_strength_factor,
            bias_chain_strength=False,
            error_correction=True,
            embedding_cache_dir=dwave_embedding_cache_dir,
            title=dwave_title,
        )
        solver_model_list.append((dwave_quantum, QUBOModelName.MAXIMUMCUTQUBO))

    run_benchmark_on_library(
        problem_name=PROBLEM_NAME,
        library_name=library_dir,
        solver_model_list=solver_model_list,
        overwrite=False,
        interactive=False,
        instance_keys=list(library["instances"]),
    )

    loaded_results = _write_summary(
        library=library,
        library_number=library_number,
        solver_model_list=solver_model_list,
        solutions_dir=solutions_dir,
    )
    _write_visualizations(
        library_number=library_number,
        solver_model_list=solver_model_list,
        loaded_results=loaded_results,
    )


if __name__ == "__main__":
    main()
