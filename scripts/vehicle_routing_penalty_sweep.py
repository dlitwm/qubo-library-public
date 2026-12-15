"""Tiny local penalty sweep for TSP instances represented as one-vehicle VRPs.

Run from the repository root:
    python scripts/vehicle_routing_penalty_sweep.py

This is a smoke-test/demo, not a publication-quality benchmark. It uses one
fixed instance per size and local simulated annealing only; no QPU is called.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

from qubo_library.benchmark.benchmark import run_benchmark_on_library
from qubo_library.benchmark.instance_generator import (
    generate_random_vehicle_routing_instance,
)
from qubo_library.benchmark.library_generator import generate_and_dump_library
from qubo_library.benchmark.model_variant import ModelVariant
from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.enums.parameters import VehicleRoutingParameter
from qubo_library.enums.problemnames import ProblemName
from qubo_library.interface.library_import import read_library_return_solutions
from qubo_library.model.qubo_models.vehicle_routing_qubo import (
    VehicleRoutingQUBOModel,
)
from qubo_library.solve.qubo_solvers.simulated_annealing_solver import (
    SimulatedAnnealingSolver,
)
from qubo_library.visualize.visualize import visualize_library_results

PROBLEM_NAME = ProblemName.VEHICLEROUTINGPROBLEM
NODE_COUNTS = (5, 8, 10)
PENALTY_SCALES = (0.9, 1.0, 1.15, 1.25, 1.35, 1.5)
INSTANCE_SEED_BASE = 24000
SOLVER_TITLE = "Local SA"


def _build_library() -> dict:
    variants = [
        ModelVariant(
            title=f"Penalty x{scale:.2f}",
            model_name=QUBOModelName.VEHICLEROUTINGQUBO,
        )
        for scale in PENALTY_SCALES
    ]
    instances = {}

    for node_count in NODE_COUNTS:
        model_parameters = generate_random_vehicle_routing_instance(
            n=node_count,
            m=1,
            k=node_count - 1,
            seed=INSTANCE_SEED_BASE + node_count,
        )
        default_model = VehicleRoutingQUBOModel(
            distance_matrix=model_parameters[
                VehicleRoutingParameter.DISTANCEMATRIX.value
            ],
            num_vehicles=model_parameters[VehicleRoutingParameter.NUMVEHICLES.value],
            vehicle_capacity=model_parameters[
                VehicleRoutingParameter.VEHICLECAPACITY.value
            ],
        )
        default_penalties = [float(value) for value in default_model.penalty_factors]

        instances[str((node_count, 0))] = {
            "model_parameters": model_parameters,
            "penalty_factors_by_variant": {
                variant.title: [scale * penalty for penalty in default_penalties]
                for scale, variant in zip(PENALTY_SCALES, variants)
            },
        }

    return {
        "problem_name": PROBLEM_NAME,
        "model_variants": variants,
        "N": list(NODE_COUNTS),
        "num_problems_per_size": 1,
        "num_instances": len(instances),
        "num_reruns_qubo": 1,
        "instance_seed_base": INSTANCE_SEED_BASE,
        "vehicles_by_size": {node_count: 1 for node_count in NODE_COUNTS},
        "instances": instances,
    }


def _write_summary(library_number: int) -> Path:
    solutions, _ = read_library_return_solutions(PROBLEM_NAME, library_number)
    rows = []

    for node_count in NODE_COUNTS:
        instance = solutions[str((node_count, 0))]
        for scale in PENALTY_SCALES:
            title = f"Penalty x{scale:.2f}"
            result = instance[str((SOLVER_TITLE, title))]
            run_indices = sorted(result["feasible"])
            feasible_indices = [
                index for index in run_indices if result["feasible"][index]
            ]
            feasible_objectives = [
                float(result["problem_values"][index])
                for index in feasible_indices
                if result["problem_values"].get(index) is not None
            ]
            runtimes = [
                float(result["runtimes"][index])
                for index in run_indices
                if result["runtimes"].get(index) is not None
            ]
            rows.append(
                {
                    "nodes": node_count,
                    "penalty_scale": scale,
                    "feasible_runs": len(feasible_indices),
                    "total_runs": len(run_indices),
                    "best_feasible_tour_length": (
                        min(feasible_objectives) if feasible_objectives else ""
                    ),
                    "runtime_seconds": mean(runtimes) if runtimes else "",
                }
            )

    output_dir = (
        Path("qubo_library")
        / "data"
        / "usecases"
        / PROBLEM_NAME.value
        / "Solutions"
        / f"Library_{library_number}"
    )
    summary_path = output_dir / "penalty_sweep_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nFeasibility and best feasible tour length:")
    print("nodes  scale  feasible  best_tour_length")
    for row in rows:
        objective = row["best_feasible_tour_length"]
        objective_text = f"{objective:.4f}" if objective != "" else "n/a"
        print(
            f"{row['nodes']:>5}  {row['penalty_scale']:>5.2f}  "
            f"{row['feasible_runs']}/{row['total_runs']:<7} "
            f"{objective_text}"
        )
    print(f"\nSummary saved to: {summary_path}")
    return summary_path


def _write_plots(library_number: int) -> None:
    pairs = {
        str((SOLVER_TITLE, f"Penalty x{scale:.2f}")): f"Penalty x{scale:.2f}"
        for scale in PENALTY_SCALES
    }
    common_plot_options = {
        "y": {pair: "problem_values" for pair in pairs},
        "label_map": pairs,
        "save_figure": True,
        "show_figure": False,
        "file_formats": ["png"],
        "connect_points": False,
        "ylabel": "unweighted tour length",
        "xlabel": "instance (node count)",
        "legend_position": "upper_left",
    }

    visualize_library_results(
        PROBLEM_NAME,
        library_number,
        filename="tsp_penalty_objective",
        title="One-vehicle VRP/TSP: tour length by penalty scale",
        **common_plot_options,
    )
    visualize_library_results(
        PROBLEM_NAME,
        library_number,
        filename="tsp_penalty_objective_normalized",
        title="Per-instance normalized tour length",
        ylabel="normalized tour length (0=best, 1=worst)",
        normalize=True,
        **{key: value for key, value in common_plot_options.items() if key != "ylabel"},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library-number",
        type=int,
        default=9200,
        help="new library ID (default: 9200); existing libraries are not overwritten",
    )
    args = parser.parse_args()

    repository_root = Path(__file__).resolve().parents[1]
    if Path.cwd().resolve() != repository_root:
        raise RuntimeError(
            f"Run this script from the repository root: {repository_root}"
        )

    library_name = f"Library_{args.library_number}"
    usecase_path = Path("qubo_library") / "data" / "usecases" / PROBLEM_NAME.value
    for folder in ("Instances", "Solutions"):
        existing_path = usecase_path / folder / library_name
        if existing_path.exists():
            raise FileExistsError(
                f"{existing_path} already exists; choose another --library-number."
            )

    library = _build_library()
    generate_and_dump_library(library, library_number=args.library_number)

    solver = SimulatedAnnealingSolver(
        title=SOLVER_TITLE,
        num_reads=20,
        num_sweeps=100,
    )
    solver_model_list = [(solver, variant) for variant in library["model_variants"]]
    run_benchmark_on_library(
        problem_name=PROBLEM_NAME,
        library_name=library_name,
        solver_model_list=solver_model_list,
        overwrite=False,
        interactive=False,
    )

    _write_summary(args.library_number)
    _write_plots(args.library_number)


if __name__ == "__main__":
    main()
