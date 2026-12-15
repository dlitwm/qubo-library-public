import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from dwave.samplers import SteepestDescentSolver
from dwave.system import DWaveSampler, EmbeddingComposite, FixedEmbeddingComposite

from qubo_library.enums.solvernames import SolverName
from qubo_library.model.qubo_models.qubo_model import QUBOModel
from qubo_library.solve.solver import Solver


class DWaveQuantumSolver(Solver):
    """
    Solves a QuboModel with DWaves Quantum Device.

    Set ``embedding_cache_dir`` to reuse embeddings for matching logical and hardware
    topologies.

    Set ``chain_strength_factor`` to scale the maximum absolute quadratic bias.
    """

    def __init__(self, **kwargs):

        super().__init__(
            solver_name=SolverName.DWAVEQUANTUMSOLVER,
            solver_type="QUBO",
            title=kwargs.get("title", None),
        )

        self._num_reads = kwargs.get("num_reads", 100)
        self._chain_strength = kwargs.get("chain_strength", None)
        self._chain_strength_factor = kwargs.get("chain_strength_factor")
        if self._chain_strength is not None and self._chain_strength_factor is not None:
            raise ValueError(
                "Set either chain_strength or chain_strength_factor, not both."
            )
        if self._chain_strength_factor is not None and self._chain_strength_factor <= 0:
            raise ValueError("chain_strength_factor must be positive.")
        self._bias_chain_strength = kwargs.get("bias_chain_strength", True)
        self._error_correction = kwargs.get("error_correction", True)
        embedding_cache_dir = kwargs.get("embedding_cache_dir")
        self._embedding_cache_dir = (
            Path(embedding_cache_dir) if embedding_cache_dir is not None else None
        )
        with open("qubo_library\\data\\admin\\dwave_token", "r") as file:
            token = file.read()
        self._sampler_name = kwargs.get("sampler_name", None)
        self._sampler = DWaveSampler(token=token, solver=self._sampler_name)
        self._error_correction_sampler = SteepestDescentSolver()
        self._embedding = EmbeddingComposite(self._sampler)
        self._params = {
            "num_reads": self.num_reads,
            "sampler": self._sampler_name,
            "chain_strength": self._chain_strength,
            "chain_strength_factor": self._chain_strength_factor,
            "bias_chain_strength": self._bias_chain_strength,
            "error_correction": self._error_correction,
            "embedding_cache_dir": (
                str(self._embedding_cache_dir)
                if self._embedding_cache_dir is not None
                else None
            ),
        }
        self.set_params(self._params)

    @staticmethod
    def _encode_cache_label(label):
        if label is not None and not isinstance(label, (str, int, float, bool)):
            raise TypeError(
                "Embedding cache labels must be JSON-compatible scalar values."
            )
        return [type(label).__name__, label]

    @staticmethod
    def _decode_cache_label(label):
        label_type, value = label
        if label_type == "str" and isinstance(value, str):
            return value
        if (
            label_type == "int"
            and isinstance(value, int)
            and not isinstance(value, bool)
        ):
            return value
        if label_type == "float" and isinstance(value, float):
            return value
        if label_type == "bool" and isinstance(value, bool):
            return value
        if label_type == "NoneType" and value is None:
            return None
        raise ValueError("Invalid label in embedding cache.")

    def _embedding_cache_key(self, model):
        sort_key = lambda label: json.dumps(
            label, sort_keys=True, separators=(",", ":")
        )
        source_nodes = [self._encode_cache_label(node) for node in model.bqm.variables]
        source_nodes.sort(key=sort_key)
        source_edges = []
        for u, v in model.bqm.quadratic:
            edge = [self._encode_cache_label(u), self._encode_cache_label(v)]
            edge.sort(key=sort_key)
            source_edges.append(edge)
        source_edges.sort(key=sort_key)

        target_nodes = [
            self._encode_cache_label(node) for node in self._sampler.nodelist
        ]
        target_nodes.sort(key=sort_key)
        target_edges = []
        for u, v in self._sampler.edgelist:
            edge = [self._encode_cache_label(u), self._encode_cache_label(v)]
            edge.sort(key=sort_key)
            target_edges.append(edge)
        target_edges.sort(key=sort_key)

        solver_id = getattr(
            getattr(self._sampler, "solver", None), "id", self._sampler_name
        )
        cache_key = json.dumps(
            {
                "solver": solver_id,
                "source_nodes": source_nodes,
                "source_edges": source_edges,
                "target_nodes": target_nodes,
                "target_edges": target_edges,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(cache_key.encode("utf-8")).hexdigest()

    def _validate_embedding(self, embedding, model):
        if set(embedding) != set(model.bqm.variables):
            raise ValueError("Cached embedding does not match the model variables.")
        target_nodes = set(self._sampler.nodelist)
        for chain in embedding.values():
            if not chain or not set(chain).issubset(target_nodes):
                raise ValueError("Cached embedding contains invalid hardware nodes.")

    def _load_embedding_cache(self, cache_path, cache_key, model):
        if not cache_path.is_file():
            return None
        with cache_path.open("r", encoding="utf-8") as cache_file:
            cached = json.load(cache_file)
        if cached.get("cache_key") != cache_key:
            raise ValueError("Embedding cache key does not match its file.")
        embedding = {}
        for source, chain in cached["embedding"]:
            embedding[self._decode_cache_label(source)] = [
                self._decode_cache_label(node) for node in chain
            ]
        self._validate_embedding(embedding, model)
        return embedding

    def _save_embedding_cache(self, cache_path, cache_key, embedding, model):
        self._validate_embedding(embedding, model)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        sort_key = lambda label: json.dumps(
            self._encode_cache_label(label), sort_keys=True, separators=(",", ":")
        )
        cached_embedding = [
            [
                self._encode_cache_label(source),
                [self._encode_cache_label(node) for node in embedding[source]],
            ]
            for source in sorted(embedding, key=sort_key)
        ]
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=cache_path.parent, delete=False
            ) as cache_file:
                temporary_path = Path(cache_file.name)
                json.dump(
                    {"cache_key": cache_key, "embedding": cached_embedding},
                    cache_file,
                    indent=2,
                )
            os.replace(temporary_path, cache_path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def solve(self, model: QUBOModel):
        """
        Solve method of solver.

        Parameters
        ----------
        model : QuboModel
            The model to be solved.

        Returns
        -------
        dict
            The solution to the problem in the form {varname: value} where varname is the value of the variable
            and value in {0, 1} is its value.
        """

        self._last_run_information = {}
        self._last_run_problem_instance_id = model.problem_instance_id
        self._last_run_model_instance_id = model.model_instance_id
        self._last_run_model = model
        self._last_run_problem_name = model.problem_name

        if self.num_reads is None:
            self.num_reads = model.num_qubo_variables * 10
        chain_strength = self._chain_strength
        if chain_strength is None and (
            self._chain_strength_factor is not None or self._bias_chain_strength
        ):
            max_bias = max(
                (abs(bias) for bias in model.bqm.quadratic.values()), default=1.0
            )
            if self._chain_strength_factor is not None:
                chain_strength = max_bias * self._chain_strength_factor
            else:
                chain_strength = max_bias * 2.5
        self._last_run_solver_settings = {
            "num_reads": self.num_reads,
            "chain_strength": chain_strength,
            "chain_strength_factor": self._chain_strength_factor,
            "bias_chain_strength": self._bias_chain_strength,
            "error_correction": self._error_correction,
        }

        print(
            "\n----------------------------------------------------------------------------- "
        )
        print(
            f"Running DWave Quantum AS {self._sampler_name} | {model.problem_name} | {model.num_qubo_variables} Variables  \n \
              Solver Settings: {self.num_reads} num reads | chain_strength={chain_strength} | bias_chain_strength={self._bias_chain_strength} | error_correction={self._error_correction}"
        )
        print(
            "----------------------------------------------------------------------------- \n"
        )

        call_started_at_utc = datetime.now(timezone.utc).isoformat()
        tic = time.perf_counter()
        sample_kwargs = {"bqm": model.bqm, "num_reads": self.num_reads}
        if chain_strength is not None:
            sample_kwargs["chain_strength"] = chain_strength
        if self._embedding_cache_dir is None:
            response_dwave = self._embedding.sample(**sample_kwargs)
        else:
            cache_key = self._embedding_cache_key(model)
            cache_path = self._embedding_cache_dir / f"{cache_key}.json"
            embedding = self._load_embedding_cache(cache_path, cache_key, model)
            if embedding is None:
                embedding_sample_kwargs = dict(sample_kwargs)
                embedding_sample_kwargs["return_embedding"] = True
                response_dwave = self._embedding.sample(**embedding_sample_kwargs)
                embedding_context = response_dwave.info["embedding_context"]
                embedding = embedding_context["embedding"]
                self._save_embedding_cache(cache_path, cache_key, embedding, model)
                cache_status = "miss"
            else:
                embedding_sampler = FixedEmbeddingComposite(
                    self._sampler, embedding=embedding
                )
                response_dwave = embedding_sampler.sample(**sample_kwargs)
                cache_status = "hit"
            self._last_run_information["embedding_cache"] = {
                "id": cache_key,
                "status": cache_status,
            }
        if self._error_correction:
            response = self._error_correction_sampler.sample(
                model.bqm,
                initial_states={
                    var: int(response_dwave.first.sample[var])
                    for var in response_dwave.first.sample
                },
            )
        else:
            response = response_dwave
        self._last_run_runtime = time.perf_counter() - tic
        response_info = response_dwave.info
        sampler_id = getattr(
            getattr(self._sampler, "solver", None), "id", self._sampler_name
        )
        self._last_run_information.update(
            {
                "timing": response_info["timing"],
                "dwave_sampler_id": sampler_id,
                "call_started_at_utc": call_started_at_utc,
                "call_completed_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        if response_info.get("problem_id") is not None:
            self._last_run_information["dwave_problem_id"] = response_info["problem_id"]
        record_fields = response_dwave.record.dtype.names or ()
        if {"chain_break_fraction", "num_occurrences"}.issubset(record_fields):
            chain_break_fractions = response_dwave.record.chain_break_fraction
            num_occurrences = response_dwave.record.num_occurrences
            if len(chain_break_fractions):
                total_occurrences = sum(num_occurrences)
                self._last_run_information.update(
                    {
                        "chain_break_fraction_mean": float(
                            sum(
                                fraction * count
                                for fraction, count in zip(
                                    chain_break_fractions, num_occurrences
                                )
                            )
                            / total_occurrences
                        ),
                        "chain_break_fraction_max": float(max(chain_break_fractions)),
                    }
                )
        if self._error_correction:
            self._last_run_information.update(
                {"timing_error_correction": response.info.get("timing", {})}
            )
            self._last_run_information.update(
                {"solution_value_dwave": response_dwave.first.energy}
            )
            self._last_run_information.update(
                {"solution_value_after_error_correction": response.first.energy}
            )
        self._last_run_information.update({"chain_strength": chain_strength})
        self._last_run_solution = {
            varname: int(response.first.sample[varname])
            for varname in response.first.sample
        }
        self._last_run_value, self._last_run_penalty_values = model.evaluate(
            self._last_run_solution
        )
        self._last_run_value = response.first.energy
        self._last_run_problem_value = model.get_problem_value(self._last_run_solution)
        self._last_run_information.update(
            {
                "problem_value": self._last_run_problem_value,
                "penalty_values": self._last_run_penalty_values,
            }
        )

        return self._last_run_solution

    @property
    def num_reads(self):
        """
        Getter for num_reads parameter.

        Returns
        -------
        int
            _description_
        """
        return self._num_reads

    @num_reads.setter
    def num_reads(self, num_reads: int):
        self._num_reads = num_reads

    def set_num_reads(self, num_reads: int):
        """
        Setter for num_reads parameter.

        Parameters
        ----------
        num_reads : int
            _description_
        """
        self.num_reads = num_reads

    @property
    def chain_strength(self):
        return self._chain_strength

    @chain_strength.setter
    def chain_strength(self, chain_strength):
        self._chain_strength = chain_strength

    def set_chain_strength(self, chain_strength):
        self.chain_strength = chain_strength

    @property
    def error_correction(self):
        return self._error_correction

    @error_correction.setter
    def error_correction(self, error_correction: bool):
        self._error_correction = error_correction

    def set_error_correction(self, error_correction: bool):
        self.error_correction = error_correction
