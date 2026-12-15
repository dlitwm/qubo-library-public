from qubo_library.enums.parameters import DummyParameter
from qubo_library.enums.problemnames import ProblemName
from qubo_library.model.problem import Problem


class DummyProblem(Problem):
    """Class for Dummy Problem."""

    def __init__(
        self,
        dummy_parameter_0,
        dummy_parameter_1,
        problem_instance_id: str | None = None,
    ):

        # Basic Data
        self._problem_name = ProblemName.DUMMYPROBLEM
        self._problem_instance_id = problem_instance_id

        # Model Data
        self._dummy_parameter_0 = dummy_parameter_0
        self._dummy_parameter_1 = dummy_parameter_1
        self._model_parameters = {
            DummyParameter.DUMMYPARAMETER0: self._dummy_parameter_0,
            DummyParameter.DUMMYPARAMETER1: self._dummy_parameter_1,
        }
