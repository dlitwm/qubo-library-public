import os
import unittest
from pathlib import Path

_DWAVE_TOKEN_PATH = Path("qubo_library/data/admin/dwave_token")
_RUN_EXTERNAL_SOLVER_TESTS = os.getenv("QUBO_RUN_EXTERNAL_SOLVER_TESTS") == "1"


def _has_dwave_token() -> bool:
    try:
        return _DWAVE_TOKEN_PATH.is_file() and bool(
            _DWAVE_TOKEN_PATH.read_text().strip()
        )
    except OSError:
        return False


requires_external_dwave = unittest.skipUnless(
    _RUN_EXTERNAL_SOLVER_TESTS and _has_dwave_token(),
    "Requires D-Wave credentials and explicit opt-in via QUBO_RUN_EXTERNAL_SOLVER_TESTS=1.",
)
