import numpy as np

from qubo_library.enums.parameters import PortfolioOptimizationParameter
from qubo_library.enums.problemnames import ProblemName
from qubo_library.model.problem import Problem


class PortfolioOptimizationProblem(Problem):
    """Class for Portfolio Optimization Problem."""

    def __init__(
        self,
        weights_values: dict[int, dict[int, list[int, int]]],
        budget: int,
        verbund: list[list[int, int]],
        leistungsabschlag: dict[tuple[int, int], float],
        problem_instance_id: str = None,
    ):

        # Basic Data
        self._problem_name = ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM
        self._problem_instance_id = problem_instance_id

        # Model Data
        self._weights_values = weights_values
        self._budget = budget
        self._leistungsabschlag = leistungsabschlag
        self._verbund = verbund
        self._num_brands = len(weights_values)
        self._num_facings_per_brand = {
            brand: len(weights_values[brand]) for brand in range(self._num_brands)
        }
        self._model_parameters = {
            PortfolioOptimizationParameter.WEIGHTSVALUES.value: self._weights_values,
            PortfolioOptimizationParameter.BUDGET.value: self._budget,
            PortfolioOptimizationParameter.LEISTUNGSABSCHLAG.value: self._leistungsabschlag,
            PortfolioOptimizationParameter.VERBUND.value: self._verbund,
        }
