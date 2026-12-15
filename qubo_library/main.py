from __future__ import annotations

import os

from qubo_library.benchmark.benchmark import run_benchmark_on_library
from qubo_library.benchmark.instance_generator import (
    generate_random_container_scheduling_instance,
    generate_random_maximum_cut_instance,
    generate_random_portfolio_optimization_instance,
    generate_random_vehicle_routing_instance,
    generate_random_weighted_independent_set_instance,
)
from qubo_library.benchmark.library_generator import generate_and_dump_library
from qubo_library.enums.modelnames import MIPModelName, QUBOModelName
from qubo_library.enums.parameters import PortfolioOptimizationParameter
from qubo_library.enums.problemnames import ProblemName
from qubo_library.solve.mip_solvers.gurobi_solver import GurobiSolver
from qubo_library.solve.qubo_solvers.gurobi_qubo_solver import GurobiQUBOSolver
from qubo_library.solve.qubo_solvers.simulated_annealing_solver import (
    SimulatedAnnealingSolver,
)
from qubo_library.visualize.visualize import visualize_library_results

DEMO_LIBRARY_NUMBER = 42
DEMO_NUM_READS = 20
DEMO_NUM_SWEEPS = 100
DEMO_TIME_LIMIT = 5
DEMO_OVERWRITE = False
DEMO_HARD_OVERWRITE = False
DEMO_FILE_FORMATS = ["png"]


def _ensure_problem_directories(problem_name: ProblemName) -> None:
    base_path = f"qubo_library/data/usecases/{problem_name.value}"
    os.makedirs(f"{base_path}/Instances", exist_ok=True)
    os.makedirs(f"{base_path}/Solutions", exist_ok=True)


def _ensure_demo_library(library: dict, library_number: int) -> str:
    problem_name = library["problem_name"]
    _ensure_problem_directories(problem_name)
    library_name = f"Library_{library_number}"
    instance_path = (
        f"qubo_library/data/usecases/{problem_name.value}/Instances/{library_name}"
    )
    if not os.path.isdir(instance_path):
        generate_and_dump_library(library=library, library_number=library_number)
    return library_name


def _benchmark_solver_model_list(problem_name: ProblemName) -> list[tuple]:
    solver_model_map = {
        ProblemName.CONTAINERSCHEDULINGPROBLEM: [
            (
                GurobiSolver(title="Gurobi MIP", time_limit=DEMO_TIME_LIMIT),
                MIPModelName.CONTAINERSCHEDULINGMIP,
            ),
            (
                GurobiQUBOSolver(title="Gurobi QUBO", time_limit=DEMO_TIME_LIMIT),
                QUBOModelName.CONTAINERSCHEDULINGQUBO,
            ),
            (
                SimulatedAnnealingSolver(
                    title="Simulated Annealing",
                    num_reads=DEMO_NUM_READS,
                    num_sweeps=DEMO_NUM_SWEEPS,
                ),
                QUBOModelName.CONTAINERSCHEDULINGQUBO,
            ),
        ],
        ProblemName.VEHICLEROUTINGPROBLEM: [
            (
                GurobiSolver(title="Gurobi MIP", time_limit=DEMO_TIME_LIMIT),
                MIPModelName.VEHICLEROUTINGMIP,
            ),
            (
                GurobiQUBOSolver(title="Gurobi QUBO", time_limit=DEMO_TIME_LIMIT),
                QUBOModelName.VEHICLEROUTINGQUBO,
            ),
            (
                SimulatedAnnealingSolver(
                    title="Simulated Annealing",
                    num_reads=DEMO_NUM_READS,
                    num_sweeps=DEMO_NUM_SWEEPS,
                ),
                QUBOModelName.VEHICLEROUTINGQUBO,
            ),
        ],
        ProblemName.MAXIMUMINDEPENDENTSETPROBLEM: [
            (
                GurobiSolver(title="Gurobi MIP", time_limit=DEMO_TIME_LIMIT),
                MIPModelName.MAXIMUMINDEPENDENTSETMIP,
            ),
            (
                GurobiQUBOSolver(title="Gurobi QUBO", time_limit=DEMO_TIME_LIMIT),
                QUBOModelName.MAXIMUMINDEPENDENTSETQUBO,
            ),
            (
                SimulatedAnnealingSolver(
                    title="Simulated Annealing",
                    num_reads=DEMO_NUM_READS,
                    num_sweeps=DEMO_NUM_SWEEPS,
                ),
                QUBOModelName.MAXIMUMINDEPENDENTSETQUBO,
            ),
        ],
        ProblemName.MAXIMUMCUTPROBLEM: [
            (
                GurobiSolver(title="Gurobi MIP", time_limit=DEMO_TIME_LIMIT),
                MIPModelName.MAXIMUMCUTMIP,
            ),
            (
                GurobiQUBOSolver(title="Gurobi QUBO", time_limit=DEMO_TIME_LIMIT),
                QUBOModelName.MAXIMUMCUTQUBO,
            ),
            (
                SimulatedAnnealingSolver(
                    title="Simulated Annealing",
                    num_reads=DEMO_NUM_READS,
                    num_sweeps=DEMO_NUM_SWEEPS,
                ),
                QUBOModelName.MAXIMUMCUTQUBO,
            ),
        ],
        ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM: [
            (
                GurobiSolver(title="Gurobi MIP", time_limit=DEMO_TIME_LIMIT),
                MIPModelName.PORTFOLIOOPTIMIZATIONMIP,
            ),
            (
                GurobiQUBOSolver(title="Gurobi QUBO", time_limit=DEMO_TIME_LIMIT),
                QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO,
            ),
            (
                SimulatedAnnealingSolver(
                    title="Simulated Annealing",
                    num_reads=DEMO_NUM_READS,
                    num_sweeps=DEMO_NUM_SWEEPS,
                ),
                QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO,
            ),
        ],
    }
    return solver_model_map[problem_name]


def _portfolio_penalties(model_parameters: dict) -> list[float]:
    weights = model_parameters[PortfolioOptimizationParameter.WEIGHTSVALUES.value]
    max_value = max(
        weights[brand][facing][1] for brand in weights for facing in weights[brand]
    )
    return [2 * max_value for _ in range(3)]


def _pair_key(solver, model_name) -> str:
    return str((solver.title, model_name.value))


def _label_map(solver_model_list: list[tuple]) -> dict[str, str]:
    return {
        _pair_key(solver, model_name): solver.title
        for solver, model_name in solver_model_list
    }


def _write_demo_visualizations(
    problem_name: ProblemName, library_number: int, solver_model_list: list[tuple]
) -> None:
    pair_keys = [
        _pair_key(solver, model_name) for solver, model_name in solver_model_list
    ]
    label_map = _label_map(solver_model_list)
    plot_prefix = f"demo_{problem_name.value.lower()}"

    visualize_library_results(
        problem_name,
        library_number,
        y={pair: "runtimes" for pair in pair_keys},
        save_figure=True,
        show_figure=False,
        filename=f"{plot_prefix}_runtime",
        file_formats=DEMO_FILE_FORMATS,
        label_map=label_map,
        title=f"{problem_name.value} | runtime",
        ylabel="runtime (s)",
    )
    visualize_library_results(
        problem_name,
        library_number,
        y={pair: "problem_values" for pair in pair_keys},
        save_figure=True,
        show_figure=False,
        filename=f"{plot_prefix}_objective",
        file_formats=DEMO_FILE_FORMATS,
        label_map=label_map,
        title=f"{problem_name.value} | problem value",
        ylabel="problem value",
        connect_points=True,
        bounds=True,
    )


def _container_demo_library(library_number: int = DEMO_LIBRARY_NUMBER) -> str:
    library = {
        "problem_name": ProblemName.CONTAINERSCHEDULINGPROBLEM,
        "model_names": [
            QUBOModelName.CONTAINERSCHEDULINGQUBO,
            MIPModelName.CONTAINERSCHEDULINGMIP,
        ],
        "N": [4],
        "num_problems_per_size": 1,
        "num_instances": 1,
        "num_reruns_qubo": 1,
        "instances": {
            str((4, 0)): {
                "model_parameters": generate_random_container_scheduling_instance(
                    4, 8, 2
                ),
                "penalty_factors": [100, 100, 100],
            }
        },
    }
    return _ensure_demo_library(library, library_number)


def _vehicle_routing_demo_library(library_number: int = DEMO_LIBRARY_NUMBER) -> str:
    library = {
        "problem_name": ProblemName.VEHICLEROUTINGPROBLEM,
        "model_names": [
            QUBOModelName.VEHICLEROUTINGQUBO,
            MIPModelName.VEHICLEROUTINGMIP,
        ],
        "N": [5],
        "num_problems_per_size": 1,
        "num_instances": 1,
        "num_reruns_qubo": 1,
        "instances": {
            str((5, 0)): {
                "model_parameters": generate_random_vehicle_routing_instance(
                    5, 1, 5, seed=7
                ),
                "penalty_factors": [100, 100, 100, 100],
            }
        },
    }
    return _ensure_demo_library(library, library_number)


def _independent_set_demo_library(library_number: int = DEMO_LIBRARY_NUMBER) -> str:
    library = {
        "problem_name": ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
        "model_names": [
            QUBOModelName.MAXIMUMINDEPENDENTSETQUBO,
            MIPModelName.MAXIMUMINDEPENDENTSETMIP,
        ],
        "N": [10],
        "num_problems_per_size": 1,
        "num_instances": 1,
        "num_reruns_qubo": 1,
        "instances": {
            str((10, 0)): {
                "model_parameters": generate_random_weighted_independent_set_instance(
                    10, z=0.25
                ),
                "penalty_factors": [100],
            }
        },
    }
    return _ensure_demo_library(library, library_number)


def _max_cut_demo_library(library_number: int = DEMO_LIBRARY_NUMBER) -> str:
    library = {
        "problem_name": ProblemName.MAXIMUMCUTPROBLEM,
        "model_names": [QUBOModelName.MAXIMUMCUTQUBO, MIPModelName.MAXIMUMCUTMIP],
        "N": [8],
        "num_problems_per_size": 1,
        "num_instances": 1,
        "num_reruns_qubo": 1,
        "instances": {
            str((8, 0)): {
                "model_parameters": generate_random_maximum_cut_instance(8, seed=7),
                "penalty_factors": [],
            }
        },
    }
    return _ensure_demo_library(library, library_number)


def _portfolio_demo_library(library_number: int = DEMO_LIBRARY_NUMBER) -> str:
    model_parameters = generate_random_portfolio_optimization_instance(3, 2)
    library = {
        "problem_name": ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
        "model_names": [
            QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO,
            MIPModelName.PORTFOLIOOPTIMIZATIONMIP,
        ],
        "N": [3],
        "num_problems_per_size": 1,
        "num_instances": 1,
        "num_reruns_qubo": 1,
        "instances": {
            str((3, 0)): {
                "model_parameters": model_parameters,
                "penalty_factors": _portfolio_penalties(model_parameters),
            }
        },
    }
    return _ensure_demo_library(library, library_number)


def run_container_scheduling_demo_benchmark() -> None:
    library_name = _container_demo_library(library_number=9101)
    solver_model_list = _benchmark_solver_model_list(
        ProblemName.CONTAINERSCHEDULINGPROBLEM
    )
    run_benchmark_on_library(
        problem_name=ProblemName.CONTAINERSCHEDULINGPROBLEM,
        library_name=library_name,
        solver_model_list=solver_model_list,
        overwrite=DEMO_OVERWRITE,
        hard_overwrite=DEMO_HARD_OVERWRITE,
        interactive=False,
    )
    _write_demo_visualizations(
        ProblemName.CONTAINERSCHEDULINGPROBLEM, 9101, solver_model_list
    )


def run_vehicle_routing_demo_benchmark() -> None:
    library_name = _vehicle_routing_demo_library(library_number=9102)
    solver_model_list = _benchmark_solver_model_list(ProblemName.VEHICLEROUTINGPROBLEM)
    run_benchmark_on_library(
        problem_name=ProblemName.VEHICLEROUTINGPROBLEM,
        library_name=library_name,
        solver_model_list=solver_model_list,
        overwrite=DEMO_OVERWRITE,
        hard_overwrite=DEMO_HARD_OVERWRITE,
        interactive=False,
    )
    _write_demo_visualizations(
        ProblemName.VEHICLEROUTINGPROBLEM, 9102, solver_model_list
    )


def run_independent_set_demo_benchmark() -> None:
    library_name = _independent_set_demo_library(library_number=9103)
    solver_model_list = _benchmark_solver_model_list(
        ProblemName.MAXIMUMINDEPENDENTSETPROBLEM
    )
    run_benchmark_on_library(
        problem_name=ProblemName.MAXIMUMINDEPENDENTSETPROBLEM,
        library_name=library_name,
        solver_model_list=solver_model_list,
        overwrite=DEMO_OVERWRITE,
        hard_overwrite=DEMO_HARD_OVERWRITE,
        interactive=False,
    )
    _write_demo_visualizations(
        ProblemName.MAXIMUMINDEPENDENTSETPROBLEM, 9103, solver_model_list
    )


def run_max_cut_demo_benchmark() -> None:
    library_name = _max_cut_demo_library(library_number=9104)
    solver_model_list = _benchmark_solver_model_list(ProblemName.MAXIMUMCUTPROBLEM)
    run_benchmark_on_library(
        problem_name=ProblemName.MAXIMUMCUTPROBLEM,
        library_name=library_name,
        solver_model_list=solver_model_list,
        overwrite=DEMO_OVERWRITE,
        hard_overwrite=DEMO_HARD_OVERWRITE,
        interactive=False,
    )
    _write_demo_visualizations(ProblemName.MAXIMUMCUTPROBLEM, 9104, solver_model_list)


def run_portfolio_demo_benchmark() -> None:
    library_name = _portfolio_demo_library(library_number=9105)
    solver_model_list = _benchmark_solver_model_list(
        ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM
    )
    run_benchmark_on_library(
        problem_name=ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM,
        library_name=library_name,
        solver_model_list=solver_model_list,
        overwrite=DEMO_OVERWRITE,
        hard_overwrite=DEMO_HARD_OVERWRITE,
        interactive=False,
    )
    _write_demo_visualizations(
        ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM, 9105, solver_model_list
    )


def main() -> None:
    run_max_cut_demo_benchmark()
    run_container_scheduling_demo_benchmark()
    run_vehicle_routing_demo_benchmark()
    run_independent_set_demo_benchmark()
    run_portfolio_demo_benchmark()


if __name__ == "__main__":
    main()
