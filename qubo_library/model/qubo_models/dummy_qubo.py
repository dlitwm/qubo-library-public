import warnings
from collections.abc import Sequence

from pyqubo import UserDefinedExpress
from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.model.dummy_problem import DummyProblem
from qubo_library.model.qubo_models.qubo_model import QUBOModel


class DummyQUBOModel(QUBOModel, DummyProblem):
    """
    Class for a dummy QUBO model.
    """

    def __init__(
        self,
        dummy_parameter_0,
        dummy_parameter_1,
        penalty_factors: Sequence[int] | None = None,
        problem_instance_id: str = None,
        model_instance_id: str = None,
    ):
        """
        __init__ for the MaximumCutQUBOModel class.

        Parameters
        ----------
        weighted_adjacency_matrix : np.array
            Adjacency matrix for Graph G where entry (i, j) is the weight of edge (i, j).
        penalty_factors : Sequence[int], optional
            Penalty factors for the QUBO model to balance the penalty terms.
        problem_instance_id : str, optional
            ID (hash) of the Problem, by default None
        model_instance_id : str, optional
            ID (hash) of the QuboModel, by default None
        """

        # Basic Data
        self._model_instance_id = model_instance_id
        self._qubo_model_name = QUBOModelName.DUMMYQUBO
        self._model_name = QUBOModelName.DUMMYQUBO

        if penalty_factors is None:
            self._penalty_factors = []
        else:
            self._penalty_factors = penalty_factors
        super().__init__(dummy_parameter_0, dummy_parameter_1, problem_instance_id)

        # Variables
        self._x = dict()
        self._num_variables = 0
        self._init_variable_space()

        # QUBO
        self._create_qubo_expression()
        self._num_penalties = len(self._penalties)
        self._qubo_constant = self._bqm.offset

    def _init_variable_space(self) -> None:
        """
        Set the variables for the QUBO.
        """

    def _create_qubo_expression(self) -> None:
        """
        Creates the BinaryQuadraticModel. It is the weighted sum of
        the penalty terms, added to the objective function to minimize. The penalty functions and objective function
        are created below.
        """

        print(f"Create {self.qubo_model_name.value} model and setting penalties...")

        self._penalties = []
        self._objective = self._get_objective().compile().to_bqm()
        self._bqm = (
            sum(
                self._penalty_factors[i] * self._penalties[i]
                for i in range(len(self._penalties))
            )
            + self._objective
        )

    def _get_objective(self) -> UserDefinedExpress:
        """
        The objective function

        Returns
        -------
        UserDefinedExpress
            The PyQubo Expression object of the term.
        """

        return None

    def interpret(self, solution: dict | None) -> dict:
        """
        Interpret a solution in terms of the Problem solved.

        """

    def get_problem_value(self, solution: dict) -> float:
        """
        Return the evaluation on the corresponding MIP model. If the MIP is maximizing,
        return the negative of the objective value.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        float
            The objective value as returned by the MIP for comparison.
        """

        val, penalties = self.evaluate(solution)
        if sum(penalties) > 0:
            warnings.warn(
                "Warning: Solution is infeasible. No corresponding MIP value existing."
            )

        return -val  # return val
