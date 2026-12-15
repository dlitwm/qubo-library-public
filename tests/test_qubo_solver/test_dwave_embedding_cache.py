import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from qubo_library.enums.solvernames import SolverName
from qubo_library.solve.qubo_solvers import dwave_quantum_solver
from qubo_library.solve.qubo_solvers.dwave_quantum_solver import DWaveQuantumSolver
from qubo_library.solve.solver import Solver


class DummyBQM:
    def __init__(self):
        self.variables = ("x0", "x1")
        self.quadratic = {("x0", "x1"): -1.0}


class DummyModel:
    problem_instance_id = 1
    model_instance_id = 2
    problem_name = SimpleNamespace(value="test")
    num_qubo_variables = 2

    def __init__(self):
        self.bqm = DummyBQM()

    def evaluate(self, solution):
        return -1.0, {}

    def get_problem_value(self, solution):
        return 1


class DummyResponse:
    def __init__(self):
        self.first = SimpleNamespace(sample={"x0": 0, "x1": 1}, energy=-1.0)
        self.info = {
            "timing": {},
            "problem_id": "test-dwave-problem",
            "embedding_context": {
                "embedding": {"x0": [10, 11], "x1": [12]},
            },
        }
        self.record = SimpleNamespace(
            dtype=SimpleNamespace(names=("chain_break_fraction", "num_occurrences")),
            chain_break_fraction=(0.0, 0.5),
            num_occurrences=(1, 3),
        )


class TestDWaveEmbeddingCache(unittest.TestCase):

    def _new_solver(self, cache_dir, sampler, embedding_sampler):
        solver = DWaveQuantumSolver.__new__(DWaveQuantumSolver)
        Solver.__init__(solver, SolverName.DWAVEQUANTUMSOLVER, "QUBO")
        solver._num_reads = 1
        solver._chain_strength = 2.5
        solver._chain_strength_factor = None
        solver._bias_chain_strength = False
        solver._error_correction = False
        solver._embedding_cache_dir = Path(cache_dir) if cache_dir is not None else None
        solver._sampler_name = "test-solver"
        solver._sampler = sampler
        solver._embedding = embedding_sampler
        solver._error_correction_sampler = None
        return solver

    def _sampler(self):
        sampler = SimpleNamespace(
            nodelist=(10, 11, 12, 13),
            edgelist=((10, 11), (11, 12), (12, 13)),
            solver=SimpleNamespace(id="test-solver"),
        )
        return sampler

    def test_cache_miss_saves_embedding_and_hit_reuses_it(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            model = DummyModel()
            sampler = self._sampler()
            embedding_sampler = Mock()
            embedding_sampler.sample.return_value = DummyResponse()
            solver = self._new_solver(cache_dir, sampler, embedding_sampler)

            solver.solve(model)

            cache_files = list(Path(cache_dir).glob("*.json"))
            self.assertEqual(len(cache_files), 1)
            self.assertEqual(
                solver.last_run_information["embedding_cache"]["status"], "miss"
            )
            self.assertEqual(
                solver.last_run_information["chain_break_fraction_mean"], 0.375
            )
            self.assertEqual(
                solver.last_run_information["dwave_problem_id"],
                "test-dwave-problem",
            )
            self.assertEqual(
                solver.last_run_information["dwave_sampler_id"], "test-solver"
            )
            started_at = datetime.fromisoformat(
                solver.last_run_information["call_started_at_utc"]
            )
            completed_at = datetime.fromisoformat(
                solver.last_run_information["call_completed_at_utc"]
            )
            self.assertEqual(started_at.tzinfo, timezone.utc)
            self.assertEqual(completed_at.tzinfo, timezone.utc)
            self.assertLessEqual(started_at, completed_at)
            embedding_sampler.sample.assert_called_once()
            self.assertTrue(
                embedding_sampler.sample.call_args.kwargs["return_embedding"]
            )

            fixed_embedding_sampler = Mock()
            fixed_embedding_sampler.sample.return_value = DummyResponse()
            unused_embedding_sampler = Mock()
            with patch.object(
                dwave_quantum_solver,
                "FixedEmbeddingComposite",
                return_value=fixed_embedding_sampler,
            ) as fixed_embedding_composite:
                solver = self._new_solver(cache_dir, sampler, unused_embedding_sampler)
                solver.solve(model)

            fixed_embedding_composite.assert_called_once_with(
                sampler,
                embedding={"x0": [10, 11], "x1": [12]},
            )
            self.assertEqual(
                solver.last_run_information["embedding_cache"]["status"], "hit"
            )
            fixed_embedding_sampler.sample.assert_called_once()
            unused_embedding_sampler.sample.assert_not_called()

    def test_cache_key_changes_with_hardware_topology(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            sampler = self._sampler()
            solver = self._new_solver(cache_dir, sampler, Mock())
            model = DummyModel()
            original_key = solver._embedding_cache_key(model)

            model.bqm.quadratic[("x0", "x1")] = -2.0
            solver._chain_strength = 10.0
            self.assertEqual(original_key, solver._embedding_cache_key(model))
            sampler.edgelist = ((10, 11), (11, 13), (12, 13))

            self.assertNotEqual(original_key, solver._embedding_cache_key(model))

    def test_cache_disabled_uses_regular_embedding_composite(self):
        embedding_sampler = Mock()
        embedding_sampler.sample.return_value = DummyResponse()
        solver = self._new_solver(None, self._sampler(), embedding_sampler)

        solver.solve(DummyModel())

        embedding_sampler.sample.assert_called_once()
        self.assertNotIn("embedding_cache", solver.last_run_information)

    def test_chain_strength_factor_scales_with_max_quadratic_bias(self):
        embedding_sampler = Mock()
        embedding_sampler.sample.return_value = DummyResponse()
        solver = self._new_solver(None, self._sampler(), embedding_sampler)
        solver._chain_strength = None
        solver._chain_strength_factor = 1.125
        model = DummyModel()
        model.bqm.quadratic[("x0", "x1")] = -4.0

        solver.solve(model)

        self.assertEqual(
            embedding_sampler.sample.call_args.kwargs["chain_strength"], 4.5
        )
        self.assertEqual(
            solver.last_run_solver_settings["chain_strength_factor"], 1.125
        )


if __name__ == "__main__":
    unittest.main()
