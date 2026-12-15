"""Vehicle-routing case study runner.

Generates a compact vehicle-routing instance library and benchmarks:
- Gurobi on the native VRP MIP formulation as an exact classical baseline
- Leap Hybrid BQM on the VRP QUBO formulation
- Leap Hybrid CQM on the binary/quadratic VRP CQM formulation
- Leap Hybrid CQM on the native VRP CQM formulation

The current VRP models in this repository optimize the sum of route lengths.
For reporting, this script therefore uses the stored model objective as the
primary metric and reports maximal route length as a secondary indicator.

Run from repo root with the project environment activated:
  python scripts/vehicle_routing_study.py
"""

from __future__ import annotations

import json
import math
import os
import random
from collections import defaultdict
from statistics import mean, median

import numpy as np
from qubo_library.benchmark.benchmark import run_benchmark_on_library
from qubo_library.benchmark.instance_generator import (
    generate_random_vehicle_routing_instance,
)
from qubo_library.benchmark.library_generator import (
    append_to_library,
    generate_and_dump_library,
)
from qubo_library.enums.modelnames import CQMModelName, MIPModelName, QUBOModelName
from qubo_library.enums.problemnames import ProblemName
from qubo_library.solve.cqm_solvers.leap_hybrid_cqm_solver import LeapHybridCQMSolver
from qubo_library.solve.mip_solvers.gurobi_solver import GurobiSolver
from qubo_library.solve.qubo_solvers.leap_hybrid_bqm_solver import LeapHybridBQMSolver
from qubo_library.visualize.visualize import visualize_library_results

PROBLEM_NAME = ProblemName.VEHICLEROUTINGPROBLEM
INSTANCE_SEED_BASE = 42


def _model_label(model_name: str) -> str | None:
    mapping = {
        MIPModelName.VEHICLEROUTINGMIP.value: "(GRB, VRPMIP)",
        MIPModelName.VEHICLEROUTINGBINARYMIP.value: "(GRB, VRPMIPB)",
        QUBOModelName.VEHICLEROUTINGQUBO.value: "(LBQM, VRPQUBO)",
        CQMModelName.VEHICLEROUTINGBINARYCQM.value: "(LCQM, VRPCQMB)",
        CQMModelName.VEHICLEROUTINGCQM.value: "(LCQM, VRPCQM)",
    }
    return mapping.get(model_name)


def _ordered_model_labels() -> list[str]:
    model_order = [
        MIPModelName.VEHICLEROUTINGBINARYMIP.value,
        MIPModelName.VEHICLEROUTINGMIP.value,
        QUBOModelName.VEHICLEROUTINGQUBO.value,
        CQMModelName.VEHICLEROUTINGBINARYCQM.value,
        CQMModelName.VEHICLEROUTINGCQM.value,
    ]
    return [
        label
        for model_name in model_order
        if (label := _model_label(model_name)) is not None
    ]


def _instance_seed(n: int, instance_index: int) -> int:
    return INSTANCE_SEED_BASE + (n * 1000) + instance_index


def _build_library_config() -> dict:
    sizes = [30, 40, 50, 60, 70, 80]
    vehicles_by_size = {30: 2, 40: 2, 50: 3, 60: 3, 70: 4, 80: 4}
    capacities_by_size = {
        n: math.ceil(((n - 1) / vehicles_by_size[n]) * 1.1) for n in sizes
    }
    num_problems_per_size = 4
    num_reruns_qubo = 3

    instances: dict[str, dict] = {}
    for n in sizes:
        for instance_index in range(num_problems_per_size):
            instance_seed = _instance_seed(n, instance_index)
            instances[str((n, instance_index))] = {
                "model_parameters": generate_random_vehicle_routing_instance(
                    n,
                    vehicles_by_size[n],
                    capacities_by_size[n],
                    seed=instance_seed,
                ),
                "penalty_factors": None,
            }

    return {
        "problem_name": PROBLEM_NAME,
        "model_names": [
            MIPModelName.VEHICLEROUTINGBINARYMIP,
            MIPModelName.VEHICLEROUTINGMIP,
            QUBOModelName.VEHICLEROUTINGQUBO,
            CQMModelName.VEHICLEROUTINGBINARYCQM,
            CQMModelName.VEHICLEROUTINGCQM,
        ],
        "N": sizes,
        "num_problems_per_size": num_problems_per_size,
        "num_instances": len(instances),
        "num_reruns_qubo": num_reruns_qubo,
        "instance_seed_base": INSTANCE_SEED_BASE,
        "seed_formula": "base + (N * 1000) + j",
        "instances": instances,
        "vehicles_by_size": vehicles_by_size,
        "capacities_by_size": capacities_by_size,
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


def _load_model_id_to_label(instance_dir: str, library_json: dict) -> dict[str, str]:
    model_id_to_label: dict[str, str] = {}
    seen_files: set[str] = set()

    for payload in library_json["instance_ids"].values():
        for model_filename in payload.get("model_filenames", {}).values():
            if model_filename in seen_files:
                continue
            seen_files.add(model_filename)
            file_path = os.path.join(instance_dir, f"{model_filename}.json")
            with open(file_path, "r", encoding="utf-8") as f:
                model_data = json.load(f)

            if "MIP_Model_Name" in model_data:
                model_name = model_data["MIP_Model_Name"]
                model_id = str(model_data["Unique_MIPModel_Identifier"])
            elif "QUBO_Model_Name" in model_data:
                model_name = model_data["QUBO_Model_Name"]
                model_id = str(model_data["Unique_QUBOModel_Identifier"])
            elif "CQM_Model_Name" in model_data:
                model_name = model_data["CQM_Model_Name"]
                model_id = str(model_data["Unique_CQMModel_Identifier"])
            else:
                continue

            label = _model_label(model_name)
            if label is not None:
                model_id_to_label[model_id] = label

    return model_id_to_label


def _load_solution_metrics(solution_path: str) -> dict[str, float | bool | None]:
    with open(solution_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    interpretation = data.get("solution_interpretation") or {}
    status = str(data.get("solution_status") or "")

    return {
        "runtime": float(data["runtime"]) if data.get("runtime") is not None else None,
        "objective": float(data["value"]) if data.get("value") is not None else None,
        "sum_route_lengths": (
            float(interpretation["sum_of_route_lengths"])
            if interpretation.get("sum_of_route_lengths") is not None
            else None
        ),
        "max_route_length": (
            float(interpretation["maximal_route_length"])
            if interpretation.get("maximal_route_length") is not None
            else None
        ),
        "feasible": "FEASIBLE" in status,
        "problem_instance_id": str(data.get("problem_instance_id")),
        "model_instance_id": str(data.get("model_instance_id")),
    }


def _write_summary_and_plots(
    library: dict,
    library_dir: str,
    instance_dir: str,
    solutions_dir: str,
) -> None:
    with open(
        os.path.join(instance_dir, f"{PROBLEM_NAME.value}_library.json"),
        "r",
        encoding="utf-8",
    ) as f:
        library_json = json.load(f)

    pid_to_n: dict[str, int] = {}
    for instance_key, payload in library_json["instance_ids"].items():
        n_val = int(instance_key.split(",")[0].split("(")[1])
        pid = payload["problem_filename"].split("_")[-1]
        pid_to_n[pid] = n_val

    model_id_to_label = _load_model_id_to_label(instance_dir, library_json)
    labels = _ordered_model_labels()

    runtime_by_n_label: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    objective_by_n_label: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    max_route_by_n_label: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    feasible_by_n_label: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for filename in os.listdir(solutions_dir):
        if not filename.endswith(".json"):
            continue
        if filename.endswith("_solver_model_pairs.json"):
            continue

        metrics = _load_solution_metrics(os.path.join(solutions_dir, filename))
        label = model_id_to_label.get(metrics["model_instance_id"])
        n_val = pid_to_n.get(metrics["problem_instance_id"])
        if label is None or n_val is None:
            continue

        if metrics["runtime"] is not None:
            runtime_by_n_label[n_val][label].append(metrics["runtime"])
        if metrics["objective"] is not None:
            objective_by_n_label[n_val][label].append(metrics["objective"])
        if metrics["max_route_length"] is not None:
            max_route_by_n_label[n_val][label].append(metrics["max_route_length"])
        feasible_by_n_label[n_val][label].append(1.0 if metrics["feasible"] else 0.0)

    summary = {
        "problem": PROBLEM_NAME.value,
        "library_number": int(library_dir.split("_")[-1]),
        "N": library["N"],
        "num_problems_per_size": library["num_problems_per_size"],
        "num_reruns_qubo": library["num_reruns_qubo"],
        "instance_seed_base": library.get("instance_seed_base"),
        "seed_formula": library.get("seed_formula"),
        "vehicles_by_size": library["vehicles_by_size"],
        "capacities_by_size": library["capacities_by_size"],
        "metric_note": {
            "primary": "value / sum_of_route_lengths",
            "secondary": "maximal_route_length",
            "reason": "Current VRP models in the repository minimize total route length.",
        },
        "results": {},
    }

    for n_val in library["N"]:
        summary["results"][str(n_val)] = {}
        for label in labels:
            runtimes = runtime_by_n_label.get(n_val, {}).get(label, [])
            objectives = objective_by_n_label.get(n_val, {}).get(label, [])
            max_routes = max_route_by_n_label.get(n_val, {}).get(label, [])
            feasible = feasible_by_n_label.get(n_val, {}).get(label, [])
            summary["results"][str(n_val)][label] = {
                "runtime_mean": mean(runtimes) if runtimes else None,
                "runtime_median": median(runtimes) if runtimes else None,
                "objective_mean": mean(objectives) if objectives else None,
                "objective_best": min(objectives) if objectives else None,
                "max_route_mean": mean(max_routes) if max_routes else None,
                "feasibility_rate": mean(feasible) if feasible else None,
                "num_runs": len(feasible),
            }

    with open(
        os.path.join(solutions_dir, "case_study_summary.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)


def _pair_key(solver_title: str, model_name: str) -> str:
    return str((solver_title, model_name))


def _write_visualizations(library_number: int, solver_model_list: list[tuple]) -> None:
    pair_keys = {
        model.value: _pair_key(solver.title, model.value)
        for solver, model in solver_model_list
    }
    file_formats = ["png", "pdf", "eps"]
    label_map = {
        pair_keys[model.value]: _model_label(model.value)
        for _solver, model in solver_model_list
        if _model_label(model.value) is not None
    }
    series_colors = ["#D86E1A", "#E9A91A", "#AD628B", "#1AA880", "#36DC76"]
    series_symbols = ["o", "s", "^", "D", "P"]

    runtime_y = {pair: "runtimes" for pair in pair_keys.values()}
    objective_y = {pair: "problem_values" for pair in pair_keys.values()}
    s = 200
    title_font_size = 30
    legend_font_size = 25
    x_label_font_size = 25
    y_label_font_size = 25
    x_tick_font_size = 25

    visualize_library_results(
        PROBLEM_NAME,
        library_number,
        y=runtime_y,
        save_figure=True,
        show_figure=False,
        filename="case_study_runtime_vrp.png",
        file_formats=file_formats,
        s=s,
        label_map=label_map,
        connect_points=True,
        color_list=series_colors,
        symbol_list=series_symbols,
        title="Vehicle Routing benchmark | runtime",
        xlabel="instance",
        ylabel="runtime (s)",
        separator_line_width=1.5,
        title_font_size=title_font_size,
        legend_font_size=legend_font_size,
        x_label_font_size=x_label_font_size,
        y_label_font_size=y_label_font_size,
        x_tick_font_size=x_tick_font_size,
    )
    visualize_library_results(
        PROBLEM_NAME,
        library_number,
        y=objective_y,
        save_figure=True,
        show_figure=False,
        filename="case_study_objective_vrp.png",
        file_formats=file_formats,
        s=s,
        label_map=label_map,
        connect_points=True,
        color_list=series_colors,
        symbol_list=series_symbols,
        title="Vehicle Routing benchmark | objective",
        xlabel="instance",
        ylabel="objective value",
        separator_line_width=1.5,
        show_horizontal_grid=False,
        legend_position="upper_left",
        title_font_size=title_font_size,
        legend_font_size=legend_font_size,
        x_label_font_size=x_label_font_size,
        y_label_font_size=y_label_font_size,
        x_tick_font_size=x_tick_font_size,
        bounds=["Gurobi_MIP"],
    )

    gurobi_pair = pair_keys[MIPModelName.VEHICLEROUTINGMIP.value]
    native_cqm_pair = pair_keys[CQMModelName.VEHICLEROUTINGCQM.value]
    visualize_library_results(
        PROBLEM_NAME,
        library_number,
        y={
            gurobi_pair: f"@{native_cqm_pair}",
            native_cqm_pair: "runtimes",
        },
        save_figure=True,
        show_figure=False,
        filename="case_study_gurobi_at_native_cqm_vrp.png",
        file_formats=file_formats,
        s=s,
        label_map={
            gurobi_pair: f"{_model_label(MIPModelName.VEHICLEROUTINGMIP.value)} @ {_model_label(CQMModelName.VEHICLEROUTINGCQM.value)}",
            native_cqm_pair: f"{_model_label(CQMModelName.VEHICLEROUTINGCQM.value)} runtime",
        },
        connect_points=True,
        color_list=[series_colors[1], series_colors[4]],
        symbol_list=[series_symbols[1], series_symbols[4]],
        title="Vehicle Routing benchmark | Gurobi time-to-target",
        xlabel="instance",
        ylabel="time (s)",
        separator_line_width=1.5,
        title_font_size=title_font_size,
        legend_font_size=legend_font_size,
        x_label_font_size=x_label_font_size,
        y_label_font_size=y_label_font_size,
        x_tick_font_size=x_tick_font_size,
    )


def main() -> None:
    random.seed(42)
    np.random.seed(42)
    gurobi_time_limit_s = 25
    leap_bqm_time_limit_s = 25
    leap_cqm_time_limit_s = 25

    library_number = 9101
    library = _build_library_config()
    library_dir = _ensure_library(library_number=library_number, library=library)

    problem_dir = f"qubo_library/data/usecases/{PROBLEM_NAME.value}"
    instance_dir = os.path.join(problem_dir, "Instances", library_dir)
    solutions_dir = os.path.join(problem_dir, "Solutions", library_dir)
    instance_keys_to_run = [str((n, 3)) for n in library["N"]]
    additional_instance_count = len(instance_keys_to_run)

    requested_bqm_seconds = (
        additional_instance_count * library["num_reruns_qubo"] * leap_bqm_time_limit_s
    )
    requested_cqm_seconds = (
        additional_instance_count
        * 2
        * library["num_reruns_qubo"]
        * leap_cqm_time_limit_s
    )
    requested_leap_seconds = requested_bqm_seconds + requested_cqm_seconds
    print(
        f"Incremental Leap budget for {additional_instance_count} new instances: "
        f"BQM={leap_bqm_time_limit_s}s x {additional_instance_count * library['num_reruns_qubo']} runs, "
        f"CQM={leap_cqm_time_limit_s}s x {additional_instance_count * 2 * library['num_reruns_qubo']} runs, "
        f"total ~{requested_leap_seconds}s ({requested_leap_seconds / 60:.1f} min)."
    )

    gurobi_binary_mip = GurobiSolver(
        time_limit=gurobi_time_limit_s, title="Gurobi_Binary_MIP"
    )
    gurobi_mip = GurobiSolver(time_limit=gurobi_time_limit_s, title="Gurobi_MIP")
    leap_bqm = LeapHybridBQMSolver(time_limit=leap_bqm_time_limit_s, title="LeapBQM")
    leap_cqm_binary = LeapHybridCQMSolver(
        time_limit=leap_cqm_time_limit_s, title="LeapCQM_binary"
    )
    leap_cqm_native = LeapHybridCQMSolver(
        time_limit=leap_cqm_time_limit_s, title="LeapCQM_native"
    )

    solver_model_list = [
        (gurobi_binary_mip, MIPModelName.VEHICLEROUTINGBINARYMIP),
        (gurobi_mip, MIPModelName.VEHICLEROUTINGMIP),
        (leap_bqm, QUBOModelName.VEHICLEROUTINGQUBO),
        (leap_cqm_binary, CQMModelName.VEHICLEROUTINGBINARYCQM),
        (leap_cqm_native, CQMModelName.VEHICLEROUTINGCQM),
    ]

    run_benchmark_on_library(
        problem_name=PROBLEM_NAME,
        library_name=library_dir,
        solver_model_list=solver_model_list,
        overwrite=False,
        interactive=False,
        instance_keys=instance_keys_to_run,
    )

    _write_summary_and_plots(
        library=library,
        library_dir=library_dir,
        instance_dir=instance_dir,
        solutions_dir=solutions_dir,
    )
    _write_visualizations(
        library_number=library_number, solver_model_list=solver_model_list
    )


if __name__ == "__main__":
    main()
