"""Run the Advantage System 6 Max-Cut benchmark at chain-strength 1.25.

Run from the repository root with the project environment:
  python scripts/max_cut_study_advantage6_cs125.py

The deterministic instance configuration matches max_cut_study.py. The first
run creates Library_10029; later runs resume incomplete work. The existing
Advantage 6 embedding cache is reused. For offline analysis of an already
complete library, run with --plots-only; no solver is initialized or called.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from . import max_cut_study as study
else:
    import scripts.max_cut_study as study

from qubo_library.benchmark.benchmark import run_benchmark_on_library
from qubo_library.enums.modelnames import MIPModelName, QUBOModelName
from qubo_library.enums.solvernames import SolverName
from qubo_library.solve.qubo_solvers.dwave_quantum_solver import DWaveQuantumSolver

LIBRARY_NUMBER = 10029
SAMPLER_NAME = "Advantage_system6"
CHAIN_STRENGTH_FACTOR = 1.25
NUM_READS = 1000
EMBEDDING_CACHE_DIR = os.path.join(
    "qubo_library", "data", "embedding_cache", "max_cut_study_advantage6"
)
EXPECTED_PAIRS = {
    ("Gurobi_MIP", "MaximumCutMIP"): SolverName.GUROBISOLVER,
    ("Gurobi_QUBO", "MaximumCutQUBO"): SolverName.GUROBIQUBOSOLVER,
    ("Simulated_Annealing", "MaximumCutQUBO"): SolverName.SIMULATEDANNEALINGSOLVER,
    ("DWave_Quantum_CS_1_25x", "MaximumCutQUBO"): SolverName.DWAVEQUANTUMSOLVER,
}


@dataclass(frozen=True)
class StoredSolver:
    title: str
    name: SolverName


def write_existing_results() -> None:
    problem_dir = Path("qubo_library") / "data" / "usecases" / study.PROBLEM_NAME.value
    library_dir = f"Library_{LIBRARY_NUMBER}"
    solutions_dir = problem_dir / "Solutions" / library_dir
    with (
        problem_dir / "Instances" / library_dir / "MaximumCutProblem_library.json"
    ).open(encoding="utf-8") as file:
        library = json.load(file)
    with (solutions_dir / "MaximumCutProblem_solver_model_pairs.json").open(
        encoding="utf-8"
    ) as file:
        stored_pairs = json.load(file)
    solver_model_list = []
    for pair, solver_name in EXPECTED_PAIRS.items():
        pair_key = str(pair)
        if (
            pair_key not in stored_pairs
            or stored_pairs[pair_key]["solver"] != solver_name.value
        ):
            raise ValueError(f"Missing or incompatible solver/model pair: {pair_key}")
        model_name = pair[1]
        model = (
            MIPModelName(model_name)
            if model_name in MIPModelName._value2member_map_
            else QUBOModelName(model_name)
        )
        solver_model_list.append((StoredSolver(pair[0], solver_name), model))
    unexpected = [
        key for key in stored_pairs if ast.literal_eval(key) not in EXPECTED_PAIRS
    ]
    if unexpected:
        raise ValueError(
            f"Unexpected solver/model pairs in analysis library: {unexpected}"
        )
    loaded_results = study._write_summary(
        library, LIBRARY_NUMBER, solver_model_list, str(solutions_dir)
    )
    study._write_visualizations(LIBRARY_NUMBER, solver_model_list, loaded_results)
    print(f"Summary and figures saved in {solutions_dir}")


def main(plots_only: bool = False) -> None:
    if plots_only:
        write_existing_results()
        return
    library = study._build_library_config()
    library_dir = study._ensure_library(library_number=LIBRARY_NUMBER, library=library)
    dwave_solver = DWaveQuantumSolver(
        num_reads=NUM_READS,
        sampler_name=SAMPLER_NAME,
        chain_strength_factor=CHAIN_STRENGTH_FACTOR,
        bias_chain_strength=False,
        error_correction=True,
        embedding_cache_dir=EMBEDDING_CACHE_DIR,
        title="DWave_Quantum_CS_1_25x",
    )

    run_benchmark_on_library(
        problem_name=study.PROBLEM_NAME,
        library_name=library_dir,
        solver_model_list=[(dwave_solver, QUBOModelName.MAXIMUMCUTQUBO)],
        overwrite=False,
        interactive=False,
        instance_keys=list(library["instances"]),
    )
    write_existing_results()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Generate the summary and figures from saved results without solver calls.",
    )
    args = parser.parse_args()
    main(plots_only=args.plots_only)
