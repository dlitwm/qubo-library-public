"""Small Max-Cut chain-strength sensitivity study.

Run from the repository root with the project environment activated:
  python scripts/max_cut_chain_strength_study.py
"""

from __future__ import annotations

import ast
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean

from qubo_library.benchmark.benchmark import run_benchmark_on_library
from qubo_library.benchmark.instance_generator import (
    generate_complete_weighted_maxcut_instance,
)
from qubo_library.benchmark.library_generator import (
    append_to_library,
    generate_and_dump_library,
)
from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.enums.problemnames import ProblemName
from qubo_library.solve.qubo_solvers.dwave_quantum_solver import DWaveQuantumSolver
from qubo_library.visualize.visualize import visualize_library_results

PROBLEM_NAME = ProblemName.MAXIMUMCUTPROBLEM
LIBRARY_NUMBER = 10026
SIZES = [50, 80, 110, 140]
CHAIN_STRENGTH_FACTORS = [0.9, 1.0, 1.125, 1.25, 1.5, 2.0, 2.5]
MAX_ACCEPTABLE_CHAIN_BREAK_FRACTION = 0.025
CHAIN_BREAK_LIMIT_SENSITIVITY_PERCENT = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0]
NUM_INSTANCES_PER_SIZE = 3
NUM_RERUNS = 3
INSTANCE_SEED_BASE = 42
NUM_READS = 1000
SAMPLER_NAME = "Advantage2_system1"
EMBEDDING_CACHE_DIR = os.path.join(
    "qubo_library", "data", "embedding_cache", "max_cut_study"
)


def _solver_title(factor: float) -> str:
    return f"DWave_CS_{factor:g}x".replace(".", "_")


def _mean(values) -> float | None:
    values = [value for value in values if value is not None]
    return mean(values) if values else None


def _decision_analysis(results: dict) -> dict:
    expected_runs = NUM_INSTANCES_PER_SIZE * NUM_RERUNS
    candidate_data = {}
    complete_factors = []

    for factor in CHAIN_STRENGTH_FACTORS:
        rows_by_size = {n: results[str(n)][str(factor)] for n in SIZES}
        complete = all(
            row["num_runs"] == expected_runs
            and row["cut_value_mean"] is not None
            and row["chain_break_fraction_mean"] is not None
            for row in rows_by_size.values()
        )
        if complete:
            complete_factors.append(factor)
        candidate_data[str(factor)] = {
            "complete": complete,
            "num_runs_by_size": {
                str(n): row["num_runs"] for n, row in rows_by_size.items()
            },
            "relative_cut_retention_by_size": {},
            "relative_cut_retention_mean": None,
            "relative_cut_retention_percent": None,
            "relative_cut_loss_percent": None,
            "mean_chain_strength": None,
            "mean_chain_break_fraction": None,
            "mean_chain_break_fraction_percent": None,
            "max_chain_break_fraction": None,
            "max_chain_break_fraction_percent": None,
            "max_chain_break_size": None,
            "equal_weight_score": None,
            "passes_chain_break_limit": False,
        }
        if complete:
            candidate_data[str(factor)]["_rows_by_size"] = rows_by_size

    if not complete_factors:
        return {
            "status": "incomplete",
            "expected_runs_per_size_factor": expected_runs,
            "message": "No factor has complete data for every configured size.",
            "candidates": candidate_data,
            "recommendations": {
                "cut_only": None,
                "chain_break_limit_then_cut": None,
                "equal_weight": None,
            },
        }

    best_cut_by_size = {
        n: max(
            candidate_data[str(factor)]["_rows_by_size"][n]["cut_value_mean"]
            for factor in complete_factors
        )
        for n in SIZES
    }

    for factor in complete_factors:
        candidate = candidate_data[str(factor)]
        rows_by_size = candidate.pop("_rows_by_size")
        relative_cut_by_size = {
            n: rows_by_size[n]["cut_value_mean"] / best_cut_by_size[n] for n in SIZES
        }
        chain_break_by_size = {
            n: rows_by_size[n]["chain_break_fraction_mean"] for n in SIZES
        }
        relative_cut_retention = mean(relative_cut_by_size.values())
        mean_chain_break = mean(chain_break_by_size.values())
        max_chain_break_size = max(chain_break_by_size, key=chain_break_by_size.get)
        max_chain_break = chain_break_by_size[max_chain_break_size]
        mean_unbroken_chain_fraction = mean(
            1.0 - chain_break_fraction
            for chain_break_fraction in chain_break_by_size.values()
        )
        candidate.update(
            {
                "relative_cut_retention_by_size": {
                    str(n): relative_cut_by_size[n] for n in SIZES
                },
                "relative_cut_retention_mean": relative_cut_retention,
                "relative_cut_retention_percent": relative_cut_retention * 100,
                "relative_cut_loss_percent": (1.0 - relative_cut_retention) * 100,
                "mean_chain_strength": mean(
                    rows_by_size[n]["chain_strength_mean"] for n in SIZES
                ),
                "mean_chain_break_fraction": mean_chain_break,
                "mean_chain_break_fraction_percent": mean_chain_break * 100,
                "max_chain_break_fraction": max_chain_break,
                "max_chain_break_fraction_percent": max_chain_break * 100,
                "max_chain_break_size": max_chain_break_size,
                "mean_unbroken_chain_fraction": mean_unbroken_chain_fraction,
                "equal_weight_score": mean(
                    (relative_cut_by_size[n] + 1.0 - chain_break_by_size[n]) / 2.0
                    for n in SIZES
                ),
                "passes_chain_break_limit": (
                    max_chain_break <= MAX_ACCEPTABLE_CHAIN_BREAK_FRACTION
                ),
            }
        )

    def _best_factor(factors: list[float], score_key: str) -> float | None:
        if not factors:
            return None
        return max(
            factors,
            key=lambda factor: (
                candidate_data[str(factor)][score_key],
                -factor,
            ),
        )

    cut_only_factor = _best_factor(complete_factors, "relative_cut_retention_mean")
    threshold_factors = [
        factor
        for factor in complete_factors
        if candidate_data[str(factor)]["passes_chain_break_limit"]
    ]
    threshold_factor = _best_factor(threshold_factors, "relative_cut_retention_mean")
    equal_weight_factor = _best_factor(complete_factors, "equal_weight_score")

    threshold_sensitivity = []
    for threshold_percent in CHAIN_BREAK_LIMIT_SENSITIVITY_PERCENT:
        eligible_factors = [
            factor
            for factor in complete_factors
            if candidate_data[str(factor)]["max_chain_break_fraction"]
            <= threshold_percent / 100
        ]
        threshold_sensitivity.append(
            {
                "max_mean_chain_break_percent": threshold_percent,
                "selected_factor": _best_factor(
                    eligible_factors, "relative_cut_retention_mean"
                ),
            }
        )

    return {
        "status": (
            "complete"
            if len(complete_factors) == len(CHAIN_STRENGTH_FACTORS)
            else "partial"
        ),
        "expected_runs_per_size_factor": expected_runs,
        "sizes_weighted_equally": True,
        "interpretation_note": (
            f"Descriptive averages only; each size has {NUM_INSTANCES_PER_SIZE} "
            f"generated instances with {NUM_RERUNS} reruns per factor."
        ),
        "cut_only_rule": (
            "Choose the factor with the highest mean, across sizes, of "
            "cut_value_mean / best_cut_value_mean_for_that_size."
        ),
        "chain_break_limit_rule": (
            "Among complete factors whose size-wise mean chain_break_fraction_mean "
            "does not exceed the limit at any size, choose the factor with the "
            "highest mean relative cut retention; break ties by lower factor."
        ),
        "chain_break_limit_percent": (MAX_ACCEPTABLE_CHAIN_BREAK_FRACTION * 100),
        "equal_weight_rule": (
            "For each size, average relative cut retention and "
            "1 - chain_break_fraction_mean with equal weight; then average "
            "the per-size scores."
        ),
        "recommendations": {
            "cut_only": cut_only_factor,
            "chain_break_limit_then_cut": threshold_factor,
            "equal_weight": equal_weight_factor,
        },
        "threshold_sensitivity": threshold_sensitivity,
        "candidates": candidate_data,
    }


def _build_library_config() -> dict:
    instances = {}
    for n in SIZES:
        for instance_index in range(NUM_INSTANCES_PER_SIZE):
            seed = INSTANCE_SEED_BASE + (n * 1000) + instance_index
            instances[str((n, instance_index))] = {
                "model_parameters": generate_complete_weighted_maxcut_instance(
                    n=n,
                    scheme="lognormal_iid",
                    wmin=0.0,
                    wmax=1.0,
                    seed=seed,
                    sigma=2.0,
                    quantile_clip=0.995,
                ),
                "penalty_factors": [],
            }
    return {
        "problem_name": PROBLEM_NAME,
        "model_names": [QUBOModelName.MAXIMUMCUTQUBO],
        "N": SIZES,
        "num_problems_per_size": NUM_INSTANCES_PER_SIZE,
        "num_instances": len(instances),
        "num_reruns_qubo": NUM_RERUNS,
        "instances": instances,
    }


def _ensure_library(library: dict) -> str:
    library_dir = f"Library_{LIBRARY_NUMBER}"
    instance_dir = os.path.join(
        "qubo_library",
        "data",
        "usecases",
        PROBLEM_NAME.value,
        "Instances",
        library_dir,
    )
    if os.path.isdir(instance_dir):
        append_to_library(library=library, library_number=LIBRARY_NUMBER)
    else:
        generate_and_dump_library(library=library, library_number=LIBRARY_NUMBER)
    return library_dir


def _write_summary(solutions_dir: str) -> str:
    checklist_path = os.path.join(
        "qubo_library",
        "data",
        "usecases",
        PROBLEM_NAME.value,
        "Instances",
        f"Library_{LIBRARY_NUMBER}",
        f"{PROBLEM_NAME.value}_checklist.json",
    )
    with open(checklist_path, encoding="utf-8") as checklist_file:
        checklist = json.load(checklist_file)

    factor_by_title = {
        _solver_title(factor): factor for factor in CHAIN_STRENGTH_FACTORS
    }
    results_by_size_factor = defaultdict(list)
    for instance_key, instance in checklist.items():
        n, _instance_index = ast.literal_eval(instance_key)
        for pair, solution_files in instance["solver_model_combinations_done"].items():
            solver_title, model_name = ast.literal_eval(pair)
            if (
                solver_title not in factor_by_title
                or model_name != QUBOModelName.MAXIMUMCUTQUBO.value
            ):
                continue
            factor = factor_by_title[solver_title]
            for filename in solution_files:
                solution_path = os.path.join(solutions_dir, f"{filename}.json")
                with open(solution_path, encoding="utf-8") as solution_file:
                    solution = json.load(solution_file)
                information = solution["information"]
                timing = information["timing"]
                results_by_size_factor[(n, factor)].append(
                    {
                        "chain_strength": information["chain_strength"],
                        "cut_value": information["problem_value"],
                        "chain_break_fraction_mean": information.get(
                            "chain_break_fraction_mean"
                        ),
                        "chain_break_fraction_max": information.get(
                            "chain_break_fraction_max"
                        ),
                        "qpu_access_time": timing.get("qpu_access_time"),
                        "runtime": solution["runtime"],
                    }
                )

    summary = {
        "library_number": LIBRARY_NUMBER,
        "sizes": SIZES,
        "instances_per_size": NUM_INSTANCES_PER_SIZE,
        "reruns_per_instance": NUM_RERUNS,
        "instance_seed_base": INSTANCE_SEED_BASE,
        "seed_formula": "INSTANCE_SEED_BASE + (n * 1000) + instance_index",
        "chain_strength_factors": CHAIN_STRENGTH_FACTORS,
        "chain_strength_definition": (
            "factor * max(abs(QUBO quadratic bias)); factor 2.5 is the existing default"
        ),
        "num_reads": NUM_READS,
        "sampler": SAMPLER_NAME,
        "expected_runs_per_size_factor": NUM_INSTANCES_PER_SIZE * NUM_RERUNS,
        "expected_qpu_calls": (
            len(SIZES)
            * NUM_INSTANCES_PER_SIZE
            * NUM_RERUNS
            * len(CHAIN_STRENGTH_FACTORS)
        ),
        "expected_embedding_misses": len(SIZES),
        "expected_embedding_misses_note": (
            "For an empty cache; existing matching embeddings are reused."
        ),
        "embedding_cache_dir": EMBEDDING_CACHE_DIR,
        "results": {},
    }
    for n in SIZES:
        summary["results"][str(n)] = {}
        for factor in CHAIN_STRENGTH_FACTORS:
            runs = results_by_size_factor[(n, factor)]
            summary["results"][str(n)][str(factor)] = {
                "num_runs": len(runs),
                "chain_strength_mean": _mean(run["chain_strength"] for run in runs),
                "cut_value_mean": _mean(run["cut_value"] for run in runs),
                "chain_break_fraction_mean": _mean(
                    run["chain_break_fraction_mean"] for run in runs
                ),
                "chain_break_fraction_max_mean": _mean(
                    run["chain_break_fraction_max"] for run in runs
                ),
                "qpu_access_time_mean_seconds": _mean(
                    run["qpu_access_time"] / 1_000_000
                    for run in runs
                    if run["qpu_access_time"] is not None
                ),
                "runtime_mean_seconds": _mean(run["runtime"] for run in runs),
            }

    summary["decision_analysis"] = _decision_analysis(summary["results"])
    summary_path = os.path.join(
        solutions_dir, "max_cut_chain_strength_study_summary.json"
    )
    with open(summary_path, "w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)
    return summary_path


def _write_visualizations() -> None:
    pair_keys = [
        str((_solver_title(factor), QUBOModelName.MAXIMUMCUTQUBO.value))
        for factor in CHAIN_STRENGTH_FACTORS
    ]
    label_map = {
        pair: f"{factor:g}x max |Q_ij|"
        for pair, factor in zip(pair_keys, CHAIN_STRENGTH_FACTORS)
    }
    plots = [
        (
            "problem_values",
            "max_cut_chain_strength_cut_value.png",
            "Max-Cut chain-strength study | cut value",
            "cut value",
            False,
        ),
        (
            "problem_values",
            "max_cut_chain_strength_cut_value_normalized.png",
            "Max-Cut chain-strength study | per-instance normalized cut value",
            "per-instance normalized cut value",
            True,
        ),
        (
            "chain_break_fraction_means",
            "max_cut_chain_strength_chain_break_fraction.png",
            "Max-Cut chain-strength study | mean chain-break fraction",
            "mean chain-break fraction",
            False,
        ),
    ]
    for metric, filename, title, ylabel, normalize in plots:
        visualize_library_results(
            PROBLEM_NAME,
            LIBRARY_NUMBER,
            y={pair: metric for pair in pair_keys},
            save_figure=True,
            show_figure=False,
            filename=filename,
            file_formats=["png", "pdf", "eps"],
            s=55 if normalize else 100,
            connect_points=True,
            range_band_alpha=0.0 if normalize else 0.5,
            range_line_width=0.0 if normalize else 1.0,
            label_map=label_map,
            title=title,
            ylabel=ylabel,
            normalize=normalize,
            dpi=300 if normalize else 800,
            instance_keys=[
                str((n, instance_index))
                for n in SIZES
                for instance_index in range(NUM_INSTANCES_PER_SIZE)
            ],
            show_horizontal_grid=False,
            legend_position="upper_left",
            separator_line_width=1.5,
            title_font_size=20,
            legend_font_size=14,
            x_label_font_size=14,
            y_label_font_size=14,
            x_tick_font_size=12,
        )


def main() -> None:
    library = _build_library_config()
    library_dir = _ensure_library(library)
    solutions_dir = os.path.join(
        "qubo_library",
        "data",
        "usecases",
        PROBLEM_NAME.value,
        "Solutions",
        library_dir,
    )

    solver_model_list = [
        (
            DWaveQuantumSolver(
                num_reads=NUM_READS,
                sampler_name=SAMPLER_NAME,
                chain_strength_factor=factor,
                bias_chain_strength=False,
                error_correction=True,
                embedding_cache_dir=EMBEDDING_CACHE_DIR,
                title=_solver_title(factor),
            ),
            QUBOModelName.MAXIMUMCUTQUBO,
        )
        for factor in CHAIN_STRENGTH_FACTORS
    ]
    run_benchmark_on_library(
        problem_name=PROBLEM_NAME,
        library_name=library_dir,
        solver_model_list=solver_model_list,
        overwrite=False,
        interactive=False,
        instance_keys=list(library["instances"]),
    )
    summary_path = _write_summary(solutions_dir)
    _write_visualizations()
    from plot_max_cut_chain_strength_calibration import plot_calibration

    plot_calibration(
        Path(summary_path),
        Path(solutions_dir) / "maxcut_chain_strength_calibration.pdf",
    )


if __name__ == "__main__":
    main()
