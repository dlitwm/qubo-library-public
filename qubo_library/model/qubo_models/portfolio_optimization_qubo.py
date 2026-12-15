import warnings
from collections.abc import Sequence
from math import log
from typing import Sequence, Tuple

from dimod import BinaryQuadraticModel
from pyqubo import Binary, UserDefinedExpress

from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.model.portfolio_optimization_problem import (
    PortfolioOptimizationProblem,
)
from qubo_library.model.qubo_models.qubo_model import QUBOModel


class PortfolioQUBOModel(QUBOModel, PortfolioOptimizationProblem):
    """
    Class for the Portfolio optimization QUBO model. A portfolio optimization problem is stated as follows: Given a
    set of products together with a number of facings (amounts) per product, buy and sell prices, and a budget, the
    goal is to chose amounts to sell of each product to maximize the total win.
    """

    def __init__(
        self,
        weights_values: dict[int, dict[int, list[int, int]]],
        budget: int,
        verbund: list[list[int, int]],
        leistungsabschlag: dict[list[int, int], float],
        penalty_factors: Sequence[int] | None = None,
        problem_instance_id: str = None,
        model_instance_id: str = None,
    ):
        """
        __init__ for the PortfolioQUBOModel class.

        Parameters
        ----------
        weights_values : dict[int, dict[int, list[int, int]]]
            A dictionary with price and gain per product and facing ('amounts'). Given product 0, we can sell either
            10 pieces or 20 pieces, i.e. facings of product 0 is {0: 10, 1: 20}. 10 pieces cost C(0, 0), 20 pieces
            C(0, 1), selling them delivers a pure win of W(0, 0) and W(0, 1), respectively. Corresponding entry in
            weights_values for product 0 is {0: {0: [C(0,1), W(0,1)], 1: [C(0,1), W(0,1)]}}.
        budget : int
            The budget to buy products.
        verbund : list[list[int, int]]
            A list of pairs (p1, p2), indicating that product p1, p2 can only be either both placed or none.
        leistungsabschlag : dict[tuple[int, int], float]
            A dictionary (p1, p2): f, indicating that if products p1, p2 are both sold, win reduces by f.
        penalty_factors : Sequence[int], optional
            Penalty factors for the QUBO model to balance the penalty terms.
        problem_instance_id : str, optional
            ID (hash) of the Problem, by default None
        model_instance_id : str, optional
            ID (hash) of the QuboModel, by default None
        """

        # Basic Data
        self._model_instance_id = model_instance_id
        self._qubo_model_name = QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO
        self._model_name = QUBOModelName.PORTFOLIOOPTIMIZATIONQUBO
        if penalty_factors is None:
            total_profit_bound = sum(
                weight_value[1]
                for weight_values in weights_values.values()
                for weight_value in weight_values.values()
            )
            self._penalty_factors = [
                total_profit_bound + 1,
                total_profit_bound + 1,
                2 * total_profit_bound + 1,
            ]
        else:
            self._penalty_factors = penalty_factors
        super().__init__(
            weights_values=weights_values,
            budget=budget,
            verbund=verbund,
            leistungsabschlag=leistungsabschlag,
            problem_instance_id=problem_instance_id,
        )

        # Variables
        self._x = dict()
        self._y = dict()
        self._slack = dict()
        self._num_variables = 0
        self._init_variable_space()

        # QUBO
        self._create_qubo_expression()
        self._num_penalties = len(self._penalties)
        self._qubo_constant = self._bqm.offset

    def _init_variable_space(self) -> None:
        """
        Set the variables for the QUBO. POP variable x[i, j] = 1 is facing j of product i is chosen. POP variable y[i]
        = 1 is product i is chosen. A set of slack variables is needed to model the budget in a binary fashion.
        """

        for i in range(self._num_brands):
            for j in range(self._num_facings_per_brand[i]):
                self._x[(i, j)] = Binary(f"x_{i}_{j}")
                self._num_variables += 1
            self._y[i] = Binary(f"y_{i}")
            self._num_variables += 1
        budget_bin_len = int(log(self._budget, 2)) + 1
        for i in range(budget_bin_len):
            self._slack[i] = Binary(f"slack_{i}")
            self._num_variables += 1
        self.slack_term = (
            sum(2**i * self._slack[i] for i in range(budget_bin_len - 1))
            + (self._budget + 1 - 2 ** (budget_bin_len - 1))
            * self._slack[budget_bin_len - 1]
        )

    def _create_qubo_expression(self) -> None:
        """
        Creates the BinaryQuadraticModel that describes the Portfolio Optimization Problem. It is the weighted sum of
        the penalty terms, added to the objective function to minimize. The penalty functions and objective function
        are created below.
        """

        print(f"Create {self.qubo_model_name.value} model and setting penalties...")

        default_term = sum(0 * self._x[var] for var in self._x)
        self._penalties = [
            (default_term + self._get_penalty_budget_limit()).compile().to_bqm(),
            (default_term + self._get_penalty_relate_x_and_y()).compile().to_bqm(),
            (default_term + self._get_penalty_verbund()).compile().to_bqm(),
        ]
        self._objective = (default_term + self._get_objective()).compile().to_bqm()
        self._bqm = (
            sum(
                self._penalty_factors[i] * self._penalties[i]
                for i in range(len(self._penalties))
            )
            + self._objective
        )

    def _get_penalty_budget_limit(self) -> UserDefinedExpress:
        """
        Assert that the weighted facing offers don't exceed the budget.

        Returns
        -------
        UserDefinedExpress
            The PyQubo Expression object of the term.
        """

        return (
            (
                sum(
                    weight_value[0] * self._x[brand, facing] ** 2
                    for brand, weight_values in self._weights_values.items()
                    for facing, weight_value in weight_values.items()
                )
                + self.slack_term
            )
            - self._budget
        ) ** 2

    def _get_penalty_relate_x_and_y(self) -> UserDefinedExpress:
        """
        Variable x_ij for each brand/facing combination and variable y_i bor each brand. y_i should be 1 if one x_ij
        is one for some j. Analogously at most x_ij should be one for each i.

        Returns
        -------
        UserDefinedExpress
            The PyQubo Expression object of the term.
        """

        return sum(
            (
                sum(
                    self._x[brand, facing]
                    for facing in range(self._num_facings_per_brand[brand])
                )
                - self._y[brand]
            )
            ** 2
            for brand in range(self._num_brands)
        )

    def _get_penalty_verbund(self) -> UserDefinedExpress:
        """
        Assert that either both items in verbund or none are placed.

        Returns
        -------
        UserDefinedExpress
            The PyQubo Expression object of the term.
        """

        return sum(
            0.5
            * (
                self._y[brand1] * (1 - self._y[brand2])
                + self._y[brand2] * (1 - self._y[brand1])
            )
            for brand1, brand2 in self._verbund
        )

    def _get_objective(self):
        def _values():
            return sum(
                weight_value[1] * self._x[brand, facing] ** 2
                for brand, weight_values in self._weights_values.items()
                for facing, weight_value in weight_values.items()
            )

        def _leistungsabschlag():
            """If some pair (i,j) is contained in the leistungsabschlag dictionary and both products i, j are placed, then
            the total value reduces by the corresponding entry leistungsabschlag[i, j].
            """

            return sum(
                self._x[brand1, k]
                * self._x[brand2, l]
                * self._leistungsabschlag[brand1, brand2]
                * (
                    self._weights_values[brand1][k][1]
                    + self._weights_values[brand2][l][1]
                )
                for brand1, brand2 in self._leistungsabschlag
                for k in range(self._num_facings_per_brand[brand1])
                for l in range(self._num_facings_per_brand[brand2])
            )

        return -(_values() - _leistungsabschlag())

    def interpret(self, solution: dict) -> dict:
        """
        Interpret a solution in terms of the Portfolio Optimization Problem. The solution is a set of products to sell together with their quantity to maximize the profit.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        dict
            Readable information about the solution.
        """
        explanation = "The solution is the 'portfolio', which is a dictionary of the form brand: (facing, price, profit). For each brand, the facing (i.e. the index of the amount) and the corresponding price and profit are given."
        explanation += (
            "\n 'investment' is the total investment and 'profit' is the total profit."
        )
        explanation += "\n 'abschlag' is the total reduction in profit due to the leistungsabschlag."
        explanation += "\n 'final_profit' is the profit after the reduction due to the leistungsabschlag and the actual objective value."
        _, penalty_values = self.evaluate(solution)
        if sum(penalty_values) > 0:
            status = "Solution is INFEASIBLE. No interpretation available."
        else:
            status = "Solution is FEASIBLE"

        if sum(penalty_values) == 0:
            interpretation = {
                "portfolio": {},
                "investment": 0,
                "profit": 0,
                "abschlag:": 0,
                "final_profit": 0,
            }
            for brand in range(self._num_brands):
                for facing in range(self._num_facings_per_brand[brand]):
                    if solution[str(self._x[brand, facing]).split("'")[1]] == 1:
                        interpretation["portfolio"][brand] = (
                            facing,
                            self._weights_values[brand][facing][0],
                            self._weights_values[brand][facing][1],
                        )
            interpretation["investment"] = sum(
                interpretation["portfolio"][brand][1]
                for brand in interpretation["portfolio"]
            )
            interpretation["profit"] = sum(
                interpretation["portfolio"][brand][2]
                for brand in interpretation["portfolio"]
            )
            interpretation["abschlag"] = sum(
                solution[str(self._x[brand1, k]).split("'")[1]]
                * solution[str(self._x[brand2, l]).split("'")[1]]
                * self._leistungsabschlag[brand1, brand2]
                * (
                    self._weights_values[brand1][k][1]
                    + self._weights_values[brand2][l][1]
                )
                for brand1, brand2 in self._leistungsabschlag
                for k in range(self._num_facings_per_brand[brand1])
                for l in range(self._num_facings_per_brand[brand2])
            )
            interpretation["final_profit"] = (
                interpretation["profit"] - interpretation["abschlag"]
            )

        else:
            interpretation = {}
        infeasibility_information = {}
        infeasibility_information.update(
            {
                "Penalty_0: Budget Limit": penalty_values[0],
                "Penalty_1: (Technical) Couple x and y.": penalty_values[1],
                "Penalty_2: Verbund: Either both items in Verbund placed or none": penalty_values[
                    2
                ],
            }
        )
        return status, explanation, interpretation, infeasibility_information

    def get_problem_value(self, solution: dict) -> float:
        """
        Return the evaluation on the corresponding MIP model. In this case, its the negation of
        the objective value.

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

        return -val
