# QCHI-Benchmark-Framework

QCHI-Benchmark-Framework is a Python framework for generating optimization benchmark libraries, exporting alternative formulations of the same problem, and comparing solver/model pairs across MIP, QUBO, and CQM pipelines.

This repository is intended as the technical companion to the associated paper. The focus here is on implementation, reproducibility, benchmark execution, and result visualization.

The documentation name is `QCHI-Benchmark-Framework`. The current Python package name in the repository is still `qubo-library`.

## License And Citation

The code in this repository is licensed under the Apache License 2.0. See [LICENSE](LICENSE).

If you use the framework in scientific work, please cite the software metadata provided in [CITATION.cff](CITATION.cff).

## Scope

The framework supports:

- shared problem definitions
- multiple formulations per problem family
- exported benchmark libraries under `qubo_library/data/usecases/...`
- solver/model benchmarking via `run_benchmark_on_library(...)`
- plot generation for runtimes, objective values, problem values, and bounds

## Implemented Problem Families

- Container Scheduling
- Vehicle Routing
- Maximum Independent Set
- Maximum Cut
- Portfolio Optimization
- General QUBO

## Model Families

- MIP models based on Pyomo
- QUBO models based on PyQUBO / BQM workflows
- CQM models based on dimod CQM workflows

## Solver Families

- `GurobiSolver` for native MIP models
- `GurobiQUBOSolver` for quadratic QUBO solving with Gurobi
- `SimulatedAnnealingSolver`
- D-Wave quantum and hybrid solvers
- QAOA-related components used in experimental study code

Actual solver availability depends on the local machine setup, licenses, and credentials.

## Installation

The project currently uses Poetry and targets Python 3.11.

```bash
poetry install
```

### Required External Dependencies

For the classical Gurobi-based paths you need a working Gurobi installation and a valid Gurobi license. This is required for:

- `GurobiSolver`
- `GurobiQUBOSolver`
- all benchmark flows that include Gurobi solver/model pairs

For D-Wave-based paths you need a token file at:

```text
qubo_library/data/admin/dwave_token
```

The file should contain the token as plain text and should be named exactly:

```text
dwave_token
```

The repository-side tests for external D-Wave access are additionally gated by the environment variable:

```text
QUBO_RUN_EXTERNAL_SOLVER_TESTS=1
```

If you do not use D-Wave solvers, you do not need this file.


This project uses various open-source libraries (e.g., NumPy, Matplotlib, Pyomo, Qiskit, etc.), 
each of which is distributed under its own license. These libraries are not distributed as part 
of this repository and must be installed separately by users.

## Entry Points And Example Runs

The most useful entry points in the repository are:

- [qubo_library/main.py](qubo_library/main.py): small demo benchmarks that generate compact libraries, run solver/model pairs via `run_benchmark_on_library(...)`, and create plots through the visualize package
- [scripts/max_cut_study.py](scripts/max_cut_study.py): technical Max-Cut study pipeline
- [scripts/vehicle_routing_study.py](scripts/vehicle_routing_study.py): technical VRP study pipeline

Run the demo benchmark flow:

```bash
poetry run python -m qubo_library.main
```

Run the Max-Cut study:

```bash
poetry run python scripts/max_cut_study.py
```

Run the vehicle-routing study:

```bash
poetry run python scripts/vehicle_routing_study.py
```

Run the unit tests:

```bash
poetry run python -m unittest discover tests -p "test*.py"
```

## Benchmark Data Flow

The benchmark pipeline is built around three layers:

1. `qubo_library/benchmark/instance_generator.py`
   Generates concrete problem parameter dictionaries.
2. `qubo_library/benchmark/library_generator.py`
   Converts instance collections into exported benchmark libraries under `qubo_library/data/usecases/<ProblemName>/Instances/Library_x`.
3. `qubo_library/benchmark/benchmark.py`
   Executes solver/model pairs on an exported library via `run_benchmark_on_library(...)` and stores outputs under `.../Solutions/Library_x`.

Each benchmark library contains problem artifacts, model artifacts, and a checklist file that allows interrupted runs to resume without recomputing completed solver/model pairs.

## Visualization

The plotting interfaces live in `qubo_library/visualize/visualize.py`.

These interfaces are used to:

- compare solver/model pairs over a benchmark library
- plot runtimes, objectives, and problem values
- render bound overlays where available
- save plots directly into the corresponding solution directory

The demo flow in [qubo_library/main.py](qubo_library/main.py) already uses these interfaces after running the small benchmark libraries.

## Repository Structure

- `qubo_library/model`: shared problem classes and concrete model implementations
- `qubo_library/build`: builders that instantiate model variants from problem/model selections
- `qubo_library/solve`: solver wrappers and solver-specific execution logic
- `qubo_library/benchmark`: instance generation, library generation, benchmark execution
- `qubo_library/interface`: import/export, serialization, and benchmark result loading
- `qubo_library/visualize`: plot generation utilities
- `scripts`: study runners and larger benchmark workflows
- `tests`: regression, verification, and solver gating helpers

## Extending The Framework

To add a new problem family:

1. Add the problem and parameter enums.
2. Implement the shared problem class.
3. Implement the desired MIP, QUBO, and/or CQM formulations.
4. Register the models in the builders and problem/model maps.
5. Add instance generators and optional library generators.
6. Add solver coverage and regression tests.
7. Add or update study scripts and README references if the new path is part of the public interface.

## Notes

- The current `import_model(...)`, `import_qubo(...)`, `import_mip(...)`, and `import_cqm(...)` paths validate the exported JSON metadata and then rebuild the corresponding model from the saved problem parameters. They do not yet deserialize native stored solver/model artifacts such as BQMs, CQMs, or backend-specific Gurobi model state yet.
