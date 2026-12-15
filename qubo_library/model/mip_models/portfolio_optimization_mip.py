import numpy as np
import pyomo.environ as pyo
import pyomo.gdp as gdp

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
        problem_instance_id: str | None = None,
        model_instance_id: str | None = None,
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
        problem_instance_id : str, optional
            ID (hash) of the Problem, by default None
        model_instance_id : str, optional
            ID (hash) of the MipModel, by default None
        """

        # Basic Data
        self._model_instance_id = model_instance_id
        self._mip_model_name = MIPModelName.PORTFOLIOOPTIMIZATIONMIP
        self._model_name = MIPModelName.PORTFOLIOOPTIMIZATIONMIP
        super().__init__(
            weights_values=weights_values,
            budget=budget,
            verbund=verbund,
            leistungsabschlag=leistungsabschlag,
            problem_instance_id=problem_instance_id,
        )

        # Variables
        self._num_variables = 0

        # MIP
        self._mip = pyo.ConcreteModel()

        # Building
        self._init_variable_space()
        self._create_mip()

    def _init_variable_space(self) -> None:
        """
        Set the variables for the MIP. VRP variable x[i, j, k] = 1 if destination i is the k'th stop of the route of
        vehicle j.
        """
        self._mip.verbund = pyo.Set(initialize=self._verbund)
        self._mip.brands = pyo.Set(initialize=range(self._num_brands))
        self._mip.facings = pyo.Set(
            initialize=range(max(self._num_facings_per_brand.values()))
        )
        self._mip.leistungsabschlag = pyo.Set(initialize=self._leistungsabschlag.keys())

        self._mip.x = pyo.Var(
            (
                (i, j)
                for i in range(self._num_brands)
                for j in range(self._num_facings_per_brand[i])
            ),
            domain=pyo.Binary,
            name="x",
        )

        self._num_variables += sum(
            self._num_facings_per_brand[brand] for brand in range(self._num_brands)
        )
        self._mip.y = pyo.Var(
            self._leistungsabschlag.keys(), domain=pyo.Binary, name="y"
        )

        self._num_variables += len(self._leistungsabschlag)
        self._mip.z = pyo.Var(
            self._leistungsabschlag.keys(), domain=pyo.NonNegativeReals, name="z"
        )
        self._num_variables += len(self._leistungsabschlag)

    def _create_mip(self) -> None:
        """
        Add constraints and objective function to model.
        """

        print(f"Create {self.mip_model_name.value} model and setting constraints...")

        self._add_constraints_one_facing_per_brand()
        self._add_constraints_budget_limit()
        self._add_constraints_verbund()
        self._add_constraints_leistungsabschlag_y()
        self._set_objective()

    def _add_constraints_budget_limit(self) -> None:
        """
        Assert that the budget is not exceeded.
        """

        def rule(model):
            return (
                sum(
                    model.x[i, j] * self._weights_values[i][j][0]
                    for i in range(self._num_brands)
                    for j in range(self._num_facings_per_brand[i])
                )
                <= self._budget
            )

        self._mip.budget_limit = pyo.Constraint(rule=rule)

    def _add_constraints_one_facing_per_brand(self) -> None:
        """
        Assert that each brand is placed at most one time.
        """

        def rule(model, i):
            return (
                sum(model.x[i, j] for j in range(self._num_facings_per_brand[i])) <= 1
            )

        self._mip.one_facing_per_brand = pyo.Constraint(self._mip.brands, rule=rule)

    def _add_constraints_verbund(self) -> None:
        """
        Assert that either both items in verbund or none are placed.
        """

        def rule(model, a, b):
            return sum(
                model.x[a, j] for j in range(self._num_facings_per_brand[a])
            ) == sum(model.x[b, j] for j in range(self._num_facings_per_brand[b]))

        self._mip.verbund_constraint = pyo.Constraint(self._mip.verbund, rule=rule)

    def _add_constraints_leistungsabschlag_y(self) -> None:
        """If products (i, j) are in leistungsabschlag and both are placed, then y[i, j] = 1."""

        def rule_1(model, a, b):
            return (
                sum(model.x[a, i] for i in range(self._num_facings_per_brand[a]))
                + sum(model.x[b, i] for i in range(self._num_facings_per_brand[b]))
                - model.y[a, b]
                <= 1
            )

        self._mip.y_lower_bound = pyo.Constraint(
            self._mip.leistungsabschlag, rule=rule_1
        )

        def rule_2(model, a, b):
            return (
                sum(model.x[a, i] for i in range(self._num_facings_per_brand[a]))
                + sum(model.x[b, i] for i in range(self._num_facings_per_brand[b]))
                >= 2 * model.y[a, b]
            )

        self._mip.y_upper_bound = pyo.Constraint(
            self._mip.leistungsabschlag, rule=rule_2
        )

        if self._leistungsabschlag:
            M_1 = (
                max(
                    [
                        sum(
                            self._weights_values[i][k][1]
                            for k in range(self._num_facings_per_brand[i])
                        )
                        + sum(
                            self._weights_values[j][l][1]
                            for l in range(self._num_facings_per_brand[j])
                        )
                        for i, j in self._leistungsabschlag
                    ]
                )
                + 1
            )
            self._mip.M_1 = pyo.Param(initialize=M_1)

            def rule_3(model, i, j):
                return model.z[i, j] <= sum(
                    model.x[i, k] * self._weights_values[i][k][1]
                    for k in range(self._num_facings_per_brand[i])
                ) + sum(
                    model.x[j, l] * self._weights_values[j][l][1]
                    for l in range(self._num_facings_per_brand[j])
                )

            self._mip.bound_z_constraint = pyo.Constraint(
                self._mip.leistungsabschlag, rule=rule_3
            )

            def rule_4(model, i, j):
                return (
                    sum(
                        model.x[i, k] * self._weights_values[i][k][1]
                        for k in range(self._num_facings_per_brand[i])
                    )
                    + sum(
                        model.x[j, l] * self._weights_values[j][l][1]
                        for l in range(self._num_facings_per_brand[j])
                    )
                ) - model.z[i, j] <= model.M_1 * (1 - model.y[i, j])

            self._mip.indicator_constraint_1 = pyo.Constraint(
                self._mip.leistungsabschlag, rule=rule_4
            )

            def rule_5(model, i, j):
                return model.z[i, j] <= model.M_1 * model.y[i, j]

            self._mip.indicator_constraint_2 = pyo.Constraint(
                self._mip.leistungsabschlag, rule=rule_5
            )

    # for (i, j) in self._leistungsabschlag:
    #    self._mip.addGenConstrIndicator(self._y[i, j], True, self._z[i, j] - (sum(self._x[i, k] * self._weights_values[i][k][1]
    #                                                                                 for k in range(self._num_facings_per_brand[i])) +
    #                                                                                 sum(self._x[j, l] * self._weights_values[j][l][1]
    #                                                                                     for l in range(self._num_facings_per_brand[j]))) == 0.0)
    #    self._mip.addGenConstrIndicator(self._y[i, j], False, self._z[i, j] == 0.0)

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
                weight_value[1] * self._mip.x[brand, facing]
                for brand, weight_values in self._weights_values.items()
                for facing, weight_value in weight_values.items()
            )

        def _leistungabschlag():
            """If some pair (i,j) is contained in the leistungsabschlag dictionary and both products i, j are placed, then
            the total value reduces by the corresponding entry leistungsabschlag[i, j].
            """
            return sum(
                self._leistungsabschlag[brand1, brand2] * self._mip.z[brand1, brand2]
                for (brand1, brand2) in self._leistungsabschlag
            )

        self._mip.objective = pyo.Objective(
            expr=_values() - _leistungabschlag(), sense=pyo.maximize
        )

    def interpret(self, solution: dict | None) -> dict:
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

        if solution is not None:
            status = "Solution is FEASIBLE"
            interpretation = {
                "portfolio": {},
                "investment": 0,
                "profit": 0,
                "abschlag:": 0,
                "final_profit": 0,
            }
            for brand in range(self._num_brands):
                for facing in range(self._num_facings_per_brand[brand]):
                    if solution[self._mip.x[brand, facing].name] == 1:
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
                self._leistungsabschlag[brand1, brand2]
                * solution[self._mip.z[brand1, brand2].name]
                for (brand1, brand2) in self._leistungsabschlag
            )
            interpretation["final_profit"] = (
                interpretation["profit"] - interpretation["abschlag"]
            )
        else:
            status = "Solution is INFEASIBLE"
            interpretation = {}
        infeasiblity_information = ""
        return status, explanation, interpretation, infeasiblity_information
