import gurobipy as gp
import numpy as np

from qubo_library.enums.modelnames import MIPModelName
from qubo_library.model.mip_models.mip_model import MIPModel
from qubo_library.model.portfolio_optimization_problem import (
    PortfolioOptimizationProblem,
)


class PortfolioOptimizationMIPModel(MIPModel, PortfolioOptimizationProblem):
    """
    Class for the Portfolio optimization MIP model. A portfolio optimization problem is stated as follows: Given a
    set of products together with a number of facings (amounts) per product, buy and sell prices, and a budget, the
    goal is to chose amounts to sell of each product to maximize the total win.
    """

    def __init__(
        self,
        weights_values: dict[int, dict[int, list[int, int]]],
        budget: int,
        verbund: list[list[int, int]],
        leistungsabschlag: dict[tuple[int, int], float],
        problem_instance_id: str = None,
        model_instance_id: str = None,
    ):
        """
        __init__ for the PortfolioMIPModel class.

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
        penalty_factors : Sequence[int]
            Penalty factors for the QUBO model to balance the penalty terms.
        """

        # Basic Data
        self._model_instance_id = model_instance_id
        self._mip_model_name = MIPModelName.PORTFOLIOOPTIMIZATIONMIP
        super().__init__(
            weights_values, budget, verbund, leistungsabschlag, problem_instance_id
        )

        # Variables
        self._x = None
        self._y = None
        self._z = None
        self._num_variables = 0

        # MIP
        self._mip = gp.Model()

        # Building
        self._init_variable_space()
        self._create_mip()

    def _init_variable_space(self) -> None:
        """
        Set the variables for the MIP. VRP variable x[i, j, k] = 1 if destination i is the k'th stop of the route of
        vehicle j.
        """

        self._x = self._mip.addVars(
            (
                (i, j)
                for i in range(self._num_brands)
                for j in range(self._num_facings_per_brand[i])
            ),
            vtype=gp.GRB.BINARY,
            name="x",
        )
        self._num_variables += sum(
            self._num_facings_per_brand[brand] for brand in range(self._num_brands)
        )
        self._y = self._mip.addVars(
            self._leistungsabschlag.keys(), vtype=gp.GRB.BINARY, name="y"
        )
        self._num_variables += len(self._leistungsabschlag)
        self._z = self._mip.addVars(
            self._leistungsabschlag.keys(), vtype=gp.GRB.CONTINUOUS, name="z"
        )
        self._num_variables += len(self._leistungsabschlag)

    def _create_mip(self) -> None:
        """
        Add constraints and objective function to model.
        """

        print("Create mip model and setting constraints...")

        self._add_constraints_one_facing_per_brand()
        self._add_constraints_budget_limit()
        self._add_constraints_verbund()
        self._add_constraints_leistungsabschlag_y()
        self._set_objective()

    def _add_constraints_budget_limit(self) -> None:
        """
        Assert that the budget is not exceeded.
        """

        self._mip.addConstr(
            sum(
                self._weights_values[i][j][0] * self._x[i, j]
                for i in range(self._num_brands)
                for j in range(self._num_facings_per_brand[i])
            )
            <= self._budget,
            name="Budget_Limit",
        )

    def _add_constraints_one_facing_per_brand(self) -> None:
        """
        Assert that each brand is placed at most one time.
        """

        self._mip.addConstrs(
            (
                sum(self._x[i, j] for j in range(self._num_facings_per_brand[i])) <= 1
                for i in range(self._num_brands)
            ),
            name="One_Facing_Per_Brand",
        )

    def _add_constraints_verbund(self) -> None:
        """
        Assert that either both items in verbund or none are placed.
        """

        self._mip.addConstrs(
            (
                sum(self._x[a, j] for j in range(self._num_facings_per_brand[a]))
                == sum(self._x[b, j] for j in range(self._num_facings_per_brand[b]))
                for a, b in self._verbund
            ),
            name="Verbund",
        )

    def _add_constraints_leistungsabschlag_y(self) -> None:
        """If products (i, j) are in leistungsabschlag and both are placed, then y[i, j] = 1."""

        self._mip.addConstrs(
            (
                sum(self._x[a, i] for i in range(self._num_facings_per_brand[a]))
                + sum(self._x[b, i] for i in range(self._num_facings_per_brand[b]))
                - self._y[a, b]
                <= 1
                for (a, b) in self._leistungsabschlag
            ),
            name="y_Lower_Bound",
        )

        self._mip.addConstrs(
            (
                sum(self._x[a, i] for i in range(self._num_facings_per_brand[a]))
                + sum(self._x[b, i] for i in range(self._num_facings_per_brand[b]))
                >= 2 * self._y[a, b]
                for (a, b) in self._leistungsabschlag
            ),
            name="y_Upper_Bound",
        )

        for i, j in self._leistungsabschlag:
            self._mip.addGenConstrIndicator(
                self._y[i, j],
                True,
                self._z[i, j]
                - (
                    sum(
                        self._x[i, k] * self._weights_values[i][k][1]
                        for k in range(self._num_facings_per_brand[i])
                    )
                    + sum(
                        self._x[j, l] * self._weights_values[j][l][1]
                        for l in range(self._num_facings_per_brand[j])
                    )
                )
                == 0.0,
            )
            self._mip.addGenConstrIndicator(self._y[i, j], False, self._z[i, j] == 0.0)

    def _set_objective(self) -> None:
        """
        The objective function, which is the sum of the route lengths of each vehicle.

        Returns
        -------
        float
            The PyQubo Expression object of the term.
        """

        def _values():
            return sum(
                weight_value[1] * self._x[brand, facing]
                for brand, weight_values in self._weights_values.items()
                for facing, weight_value in weight_values.items()
            )

        def _leistungabschlag():
            """If some pair (i,j) is contained in the leistungsabschlag dictionary and both products i, j are placed, then
            the total value reduces by the corresponding entry leistungsabschlag[i, j].
            """

            return sum(
                self._leistungsabschlag[brand1, brand2] * self._z[brand1, brand2]
                for (brand1, brand2) in self._leistungsabschlag
            )

        self._mip.setObjective(_values() - _leistungabschlag(), gp.GRB.MAXIMIZE)
