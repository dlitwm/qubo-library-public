import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from qubo_library.benchmark import ModelVariant, library_generator
from qubo_library.benchmark.benchmark import run_benchmark_on_library
from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.enums.problemnames import ProblemName
from qubo_library.interface.library_import import read_library_return_solutions
from qubo_library.solve.qubo_solvers.simulated_annealing_solver import (
    SimulatedAnnealingSolver,
)


class TestModelVariantLibraryGeneration(unittest.TestCase):

    def test_convenience_generator_accepts_named_model_variants(self):
        variants = [
            ModelVariant("QUBO baseline", QUBOModelName.MAXIMUMCUTQUBO),
            ModelVariant("QUBO alternate", QUBOModelName.MAXIMUMCUTQUBO),
        ]
        with patch.object(
            library_generator,
            "generate_random_maximum_cut_instance",
            return_value={"matrix": []},
        ):
            library = library_generator.generate_maximum_cut_library(
                dump=False,
                model_variants=variants,
            )

        self.assertEqual(library["model_variants"], variants)
        self.assertNotIn("model_names", library)

    def test_library_generator_exports_each_variant_with_its_penalty_factors(self):
        variants = [
            ModelVariant("low penalty", QUBOModelName.MAXIMUMCUTQUBO),
            ModelVariant("high penalty", QUBOModelName.MAXIMUMCUTQUBO),
        ]
        library = {
            "problem_name": ProblemName.MAXIMUMCUTPROBLEM,
            "model_variants": variants,
            "N": [1],
            "num_problems_per_size": 1,
            "num_instances": 1,
            "num_reruns_qubo": 1,
            "instances": {
                "(1, 0)": {
                    "model_parameters": {"weights": []},
                    "penalty_factors_by_variant": {
                        "low penalty": [1],
                        "high penalty": [2],
                    },
                }
            },
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            previous_cwd = os.getcwd()
            os.chdir(temp_dir)
            try:
                with (
                    patch.object(
                        library_generator.model_builder,
                        "build_model",
                        side_effect=[
                            SimpleNamespace(model_instance_id="low"),
                            SimpleNamespace(model_instance_id="high"),
                        ],
                    ) as build_model,
                    patch.object(
                        library_generator, "export_problem", return_value="problem"
                    ),
                    patch.object(library_generator, "export_model") as export_model,
                ):
                    library_generator.generate_and_dump_library(
                        library, library_number=4
                    )

                library_path = (
                    Path("qubo_library/data/usecases")
                    / ProblemName.MAXIMUMCUTPROBLEM.value
                    / "Instances/Library_4"
                )
                with open(
                    library_path
                    / f"{ProblemName.MAXIMUMCUTPROBLEM.value}_library.json",
                    encoding="utf-8",
                ) as file:
                    saved_library = json.load(file)

                self.assertEqual(
                    saved_library["model_variants"],
                    [variant.to_dict() for variant in variants],
                )
                self.assertEqual(
                    set(saved_library["instance_ids"]["(1, 0)"]["model_filenames"]),
                    {"low penalty", "high penalty"},
                )
                self.assertNotEqual(
                    saved_library["instance_ids"]["(1, 0)"]["model_filenames"][
                        "low penalty"
                    ],
                    saved_library["instance_ids"]["(1, 0)"]["model_filenames"][
                        "high penalty"
                    ],
                )
                self.assertEqual(
                    [
                        call.kwargs["penalty_factors"]
                        for call in build_model.call_args_list
                    ],
                    [[1], [2]],
                )
                self.assertEqual(export_model.call_count, 2)
            finally:
                os.chdir(previous_cwd)

    def test_append_preserves_named_variants_for_new_instances(self):
        variants = [
            ModelVariant("low penalty", QUBOModelName.MAXIMUMCUTQUBO),
            ModelVariant("high penalty", QUBOModelName.MAXIMUMCUTQUBO),
        ]

        def make_library(size, key):
            return {
                "problem_name": ProblemName.MAXIMUMCUTPROBLEM,
                "model_variants": variants,
                "N": [size],
                "num_problems_per_size": 1,
                "num_instances": 1,
                "num_reruns_qubo": 1,
                "instances": {
                    key: {
                        "model_parameters": {"size": size},
                        "penalty_factors_by_variant": {
                            "low penalty": [1],
                            "high penalty": [2],
                        },
                    }
                },
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            previous_cwd = os.getcwd()
            os.chdir(temp_dir)
            try:
                with (
                    patch.object(
                        library_generator.model_builder,
                        "build_model",
                        side_effect=[SimpleNamespace() for _ in range(4)],
                    ),
                    patch.object(
                        library_generator,
                        "export_problem",
                        side_effect=["problem-1", "problem-2"],
                    ),
                    patch.object(library_generator, "export_model"),
                ):
                    library_generator.generate_and_dump_library(
                        make_library(1, "(1, 0)"), library_number=5
                    )
                    library_generator.append_to_library(
                        make_library(2, "(2, 0)"), library_number=5
                    )

                library_path = (
                    Path("qubo_library/data/usecases")
                    / ProblemName.MAXIMUMCUTPROBLEM.value
                    / "Instances/Library_5"
                    / f"{ProblemName.MAXIMUMCUTPROBLEM.value}_library.json"
                )
                with open(library_path, encoding="utf-8") as file:
                    saved_library = json.load(file)

                self.assertEqual(saved_library["N"], [1, 2])
                self.assertEqual(saved_library["num_instances"], 2)
                self.assertEqual(
                    saved_library["model_variants"],
                    [variant.to_dict() for variant in variants],
                )
                self.assertEqual(
                    set(saved_library["instance_ids"]["(2, 0)"]["model_filenames"]),
                    {"low penalty", "high penalty"},
                )
            finally:
                os.chdir(previous_cwd)


class TestNamedModelVariantBenchmark(unittest.TestCase):

    def test_same_model_type_variants_remain_distinct_through_run_and_import(self):
        variants = [
            ModelVariant("QUBO low", QUBOModelName.MAXIMUMCUTQUBO),
            ModelVariant("QUBO high", QUBOModelName.MAXIMUMCUTQUBO),
        ]
        problem_name = ProblemName.MAXIMUMCUTPROBLEM
        library_name = "Library_7"

        with tempfile.TemporaryDirectory() as temp_dir:
            previous_cwd = os.getcwd()
            os.chdir(temp_dir)
            try:
                instances_path = (
                    Path("qubo_library/data/usecases")
                    / problem_name.value
                    / "Instances"
                    / library_name
                )
                solutions_path = (
                    Path("qubo_library/data/usecases")
                    / problem_name.value
                    / "Solutions"
                    / library_name
                )
                instances_path.mkdir(parents=True)
                solutions_path.mkdir(parents=True)

                model_filenames = {}
                models_by_filename = {}
                for index, variant in enumerate(variants):
                    filename = (
                        f"{variant.model_name.value}{variant.filename_suffix}_problem"
                    )
                    model_filenames[variant.title] = filename
                    model_id = f"model-{index}"
                    with open(
                        instances_path / f"{filename}.json",
                        "w",
                        encoding="utf-8",
                    ) as file:
                        json.dump(
                            {
                                "Model_Type": "QUBO",
                                "Unique_QUBOModel_Identifier": model_id,
                                "Num_Variables": 3 + index,
                            },
                            file,
                        )
                    models_by_filename[filename] = SimpleNamespace(
                        model_name=variant.model_name,
                        problem_instance_id="problem",
                        model_instance_id=model_id,
                    )

                library_data = {
                    "problem_name": problem_name.value,
                    "model_names": [QUBOModelName.MAXIMUMCUTQUBO.value],
                    "model_variants": [variant.to_dict() for variant in variants],
                    "N": [1],
                    "num_problems_per_size": 1,
                    "num_instances": 1,
                    "num_reruns_qubo": 1,
                    "instance_ids": {
                        "(1, 0)": {
                            "problem_filename": "Problem_problem",
                            "model_filenames": model_filenames,
                        }
                    },
                }
                checklist = {"(1, 0)": {"solver_model_combinations_done": {}}}
                with open(
                    instances_path / f"{problem_name.value}_library.json",
                    "w",
                    encoding="utf-8",
                ) as file:
                    json.dump(library_data, file)
                with open(
                    instances_path / f"{problem_name.value}_checklist.json",
                    "w",
                    encoding="utf-8",
                ) as file:
                    json.dump(checklist, file)

                solver = SimulatedAnnealingSolver(title="SA")
                solver.solve = Mock()
                solver.dump_last_solution = Mock(
                    side_effect=lambda **kwargs: kwargs["filename"]
                )

                def import_model_for_variant(**kwargs):
                    return models_by_filename[kwargs["model_filename"]]

                with patch(
                    "qubo_library.benchmark.benchmark.import_model",
                    side_effect=import_model_for_variant,
                ):
                    run_benchmark_on_library(
                        problem_name=problem_name,
                        library_name=library_name,
                        solver_model_list=[(solver, variant) for variant in variants],
                        interactive=False,
                    )

                self.assertEqual(solver.solve.call_count, 2)
                self.assertEqual(
                    [
                        call.args[0].model_instance_id
                        for call in solver.solve.call_args_list
                    ],
                    ["model-0", "model-1"],
                )

                with open(
                    instances_path / f"{problem_name.value}_checklist.json",
                    encoding="utf-8",
                ) as file:
                    completed_checklist = json.load(file)
                with open(
                    solutions_path / f"{problem_name.value}_solver_model_pairs.json",
                    encoding="utf-8",
                ) as file:
                    pair_metadata = json.load(file)

                self.assertEqual(
                    set(
                        completed_checklist["(1, 0)"]["solver_model_combinations_done"]
                    ),
                    {str(("SA", variant.title)) for variant in variants},
                )
                self.assertEqual(
                    {metadata["model"] for metadata in pair_metadata.values()},
                    {QUBOModelName.MAXIMUMCUTQUBO.value},
                )

                for index, variant in enumerate(variants):
                    pair = str(("SA", variant.title))
                    solution_filename = completed_checklist["(1, 0)"][
                        "solver_model_combinations_done"
                    ][pair][0]
                    with open(
                        solutions_path / f"{solution_filename}.json",
                        "w",
                        encoding="utf-8",
                    ) as file:
                        json.dump(
                            {
                                "solution": {"x": 1},
                                "value": float(index + 1),
                                "runtime": 0.1,
                                "model_instance_id": f"model-{index}",
                                "information": {
                                    "problem_value": float(index + 1),
                                    "penalty_values": [],
                                },
                            },
                            file,
                        )

                solutions, information = read_library_return_solutions(problem_name, 7)

                self.assertEqual(
                    information["solver_model_combinations"],
                    [str(("SA", variant.title)) for variant in variants],
                )
                for index, variant in enumerate(variants):
                    pair = str(("SA", variant.title))
                    self.assertEqual(
                        information["model_names_by_pair"][pair],
                        QUBOModelName.MAXIMUMCUTQUBO.value,
                    )
                    self.assertEqual(
                        solutions["(1, 0)"][pair]["num_variables"], 3 + index
                    )
                    self.assertEqual(
                        solutions["(1, 0)"][pair]["values"][0],
                        float(index + 1),
                    )
            finally:
                os.chdir(previous_cwd)


if __name__ == "__main__":
    unittest.main()
