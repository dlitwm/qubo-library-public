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

## Examples and study scripts

Run the commands below from the repository root. Study runners can submit jobs to
external solvers and consume solver time; they require the credentials and
licenses described above. Existing libraries and results are stored under
`qubo_library/data/usecases/<ProblemName>/Instances/Library_<number>` and
`.../Solutions/Library_<number>`.

The included study data are Maximum Cut libraries **10028** (chain-strength
calibration) and **10029** (benchmark at factor 1.25), and Vehicle Routing
libraries **9101** (benchmark) and **9200** (small penalty sweep). The scripts
below describe their configurations and result processing. These saved records
do not guarantee identical results on future solver or hardware versions.

Run the demo benchmark flow:

```bash
poetry run python -m qubo_library.main
```

Regenerate the Maximum Cut benchmark summary and figures from library 10029,
without initializing or calling a solver:

```bash
poetry run python scripts/max_cut_study_advantage6_cs125.py --plots-only
```

Regenerate the chain-strength calibration figure from the saved summary in
library 10028, without calling a solver:

```bash
poetry run python scripts/plot_max_cut_chain_strength_calibration.py
```

The remaining study entry points execute or resume benchmarks:

- [max_cut_chain_strength_advantage6.py](scripts/max_cut_chain_strength_advantage6.py) configures the Advantage system 6 calibration in library 10028. It uses [max_cut_chain_strength_study.py](scripts/max_cut_chain_strength_study.py) and the calibration plotting script.
- [max_cut_study_advantage6_cs125.py](scripts/max_cut_study_advantage6_cs125.py) runs or resumes the D-Wave part of library 10029 and analyzes its saved solver-model pairs. The classical results are already present in the supplied library.
- [max_cut_study.py](scripts/max_cut_study.py) contains the shared Maximum Cut configuration and plotting code; running it directly targets the separate library 10027.
- [vehicle_routing_study.py](scripts/vehicle_routing_study.py) runs or resumes the Vehicle Routing study in library 9101 and writes its summary and plots.
- [vehicle_routing_penalty_sweep.py](scripts/vehicle_routing_penalty_sweep.py) runs a small local simulated-annealing demonstration. Its default library 9200 is already supplied, so use an unused number to run a new sweep, for example `poetry run python scripts/vehicle_routing_penalty_sweep.py --library-number 9201`.

Run the tests without the QAOA tests:

```bash
poetry run python -m pytest --ignore=tests/test_qubo_solver/test_qaoa_solver.py tests
```

To include the QAOA tests, omit `--ignore`. The external D-Wave tests require
the opt-in described above.

### Formatting and import order

Black formats Python code; Ruff's `I` rules sort imports. With Ruff installed
in the active environment (`python -m pip install ruff`), run:

```bash
python -m ruff check --select I --fix --no-cache --exclude 'qubo_library/data,qubo_library/solve/mip/temp,*.ipynb' qubo_library scripts tests
python -m black --exclude '(^|/)(data|temp)/' qubo_library scripts tests
```

To inspect import changes without applying them, replace `--fix` with `--diff`.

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

### Named Model Variants

Use `ModelVariant` when a library needs multiple configurations of the same model formulation. The variant title is used as the model identity in exported files, solver/model pair keys, result loading, and plots; `model_name` remains the underlying MIP, QUBO, or CQM type.

```python
from qubo_library.benchmark import ModelVariant
from qubo_library.enums.modelnames import QUBOModelName

variants = [
    ModelVariant("QUBO penalty x0.5", QUBOModelName.VEHICLEROUTINGQUBO),
    ModelVariant("QUBO penalty x1.0", QUBOModelName.VEHICLEROUTINGQUBO),
]
```

Pass `model_variants=variants` to a built-in `generate_*_library` helper, or include it in a custom library dictionary passed to `generate_and_dump_library`. For instance-specific penalty values, add `penalty_factors_by_variant` to each instance payload, keyed by the exact variant title. A shared `penalty_factors` entry remains the fallback for variants without an override. Pass the same `ModelVariant` objects in `solver_model_list` to run and compare the configurations on the same instances. Titles must be unique within a library.

## Notes

- The current `import_model(...)`, `import_qubo(...)`, `import_mip(...)`, and `import_cqm(...)` paths validate the exported JSON metadata and then rebuild the corresponding model from the saved problem parameters. They do not yet deserialize native stored solver/model artifacts such as BQMs, CQMs, or backend-specific Gurobi model state yet.
