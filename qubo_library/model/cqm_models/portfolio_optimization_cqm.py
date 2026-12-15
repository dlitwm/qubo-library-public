import warnings

from dimod import CQM, Binary

from qubo_library.enums.modelnames import CQMModelName
from qubo_library.model.cqm_models.cqm_model import CQMModel
from qubo_library.model.portfolio_optimization_problem import (
    PortfolioOptimizationProblem,
)


class PortfolioOptimizationCQMModel(CQMModel, PortfolioOptimizationProblem):
    """
    CQM model for the portfolio optimization problem.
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

        self._model_instance_id = model_instance_id
        self._cqm_model_name = CQMModelName.PORTFOLIOOPTIMIZATIONCQM
        self._model_name = CQMModelName.PORTFOLIOOPTIMIZATIONCQM

        super().__init__(
            weights_values=weights_values,
            budget=budget,
            verbund=verbund,
            leistungsabschlag=leistungsabschlag,
            problem_instance_id=problem_instance_id,
        )

        self._x = {}
        self._y = {}
        self._num_variables = 0
        self._init_variable_space()

        self._cqm = CQM()
        self._create_cqm()

    def _init_variable_space(self) -> None:
        """
        x[i,j] indicates selection of facing j for brand i.
        y[i,j] indicates whether both brands in leistungsabschlag pair are selected.
        """
        for brand in range(self._num_brands):
            for facing in range(self._num_facings_per_brand[brand]):
                self._x[(brand, facing)] = Binary(f"x_{brand}_{facing}")
                self._num_variables += 1

        for brand1, brand2 in self._leistungsabschlag:
            self._y[(brand1, brand2)] = Binary(f"y_{brand1}_{brand2}")
            self._num_variables += 1

    def _create_cqm(self) -> None:
        print(f"Create {self.cqm_model_name.value} model and setting constraints...")
        self._add_constraints_one_facing_per_brand()
        self._add_constraints_budget_limit()
        self._add_constraints_verbund()
        self._add_constraints_leistungsabschlag_y()
        self._set_objective()

    def _add_constraints_budget_limit(self) -> None:
        """
        Total investment must not exceed budget.
        """
        budget_term = sum(
            self._x[(brand, facing)] * self._weights_values[brand][facing][0]
            for brand in range(self._num_brands)
            for facing in range(self._num_facings_per_brand[brand])
        )
        self._cqm.add_constraint(budget_term <= self._budget, label="budget_limit")

    def _add_constraints_one_facing_per_brand(self) -> None:
        """
        Each brand can be selected with at most one facing.
        """
        for brand in range(self._num_brands):
            brand_term = sum(
                self._x[(brand, facing)]
                for facing in range(self._num_facings_per_brand[brand])
            )
            self._cqm.add_constraint(
                brand_term <= 1, label=f"one_facing_per_brand_{brand}"
            )

    def _add_constraints_verbund(self) -> None:
        """
        Verbund brands must be selected together or not at all.
        """
        for brand1, brand2 in self._verbund:
            left = sum(
                self._x[(brand1, facing)]
                for facing in range(self._num_facings_per_brand[brand1])
            )
            right = sum(
                self._x[(brand2, facing)]
                for facing in range(self._num_facings_per_brand[brand2])
            )
            self._cqm.add_constraint(
                left - right == 0, label=f"verbund_{brand1}_{brand2}"
            )

    def _add_constraints_leistungsabschlag_y(self) -> None:
        """
        Couple y[i,j] with selection status of the corresponding brand pair.
        """
        for brand1, brand2 in self._leistungsabschlag:
            left = sum(
                self._x[(brand1, facing)]
                for facing in range(self._num_facings_per_brand[brand1])
            )
            right = sum(
                self._x[(brand2, facing)]
                for facing in range(self._num_facings_per_brand[brand2])
            )

            self._cqm.add_constraint(
                left + right - self._y[(brand1, brand2)] <= 1,
                label=f"y_lower_bound_{brand1}_{brand2}",
            )
            self._cqm.add_constraint(
                left + right - 2 * self._y[(brand1, brand2)] >= 0,
                label=f"y_upper_bound_{brand1}_{brand2}",
            )

    def _set_objective(self) -> None:
        """
        Minimize negated profit so problem value aligns with MIP/QUBO maximization convention.
        """
        values_term = sum(
            self._weights_values[brand][facing][1] * self._x[(brand, facing)]
            for brand in range(self._num_brands)
            for facing in range(self._num_facings_per_brand[brand])
        )

        abschlag_term = sum(
            self._leistungsabschlag[(brand1, brand2)]
            * self._y[(brand1, brand2)]
            * (
                sum(
                    self._weights_values[brand1][facing][1] * self._x[(brand1, facing)]
                    for facing in range(self._num_facings_per_brand[brand1])
                )
                + sum(
                    self._weights_values[brand2][facing][1] * self._x[(brand2, facing)]
                    for facing in range(self._num_facings_per_brand[brand2])
                )
            )
            for (brand1, brand2) in self._leistungsabschlag
        )

        self._cqm.set_objective(-(values_term - abschlag_term))

    def evaluate(self, solution: dict) -> float:
        return self.cqm.objective.energy(solution)

    def interpret(self, solution: dict | None) -> dict:
        explanation = "The solution is the 'portfolio', which is a dictionary of the form brand: (facing, price, profit). For each brand, the facing (i.e. the index of the amount) and the corresponding price and profit are given."
        explanation += (
            "\n 'investment' is the total investment and 'profit' is the total profit."
        )
        explanation += "\n 'abschlag' is the total reduction in profit due to the leistungsabschlag."
        explanation += "\n 'final_profit' is the profit after the reduction due to the leistungsabschlag and the actual objective value."

        if solution is None:
            status = "Solution is INFEASIBLE"
            interpretation = {}
            infeasiblity_information = ""
            return status, explanation, interpretation, infeasiblity_information

        is_feasible = True
        try:
            is_feasible = self.cqm.check_feasible(solution)
        except Exception:
            is_feasible = True

        if not is_feasible:
            status = "Solution is INFEASIBLE"
            interpretation = {}
            infeasiblity_information = ""
            return status, explanation, interpretation, infeasiblity_information

        status = "Solution is FEASIBLE"
        interpretation = {
            "portfolio": {},
            "investment": 0,
            "profit": 0,
            "abschlag:": 0,
            "abschlag": 0,
            "final_profit": 0,
        }

        for brand in range(self._num_brands):
            for facing in range(self._num_facings_per_brand[brand]):
                if solution.get(self._x[(brand, facing)].name, 0) > 0.5:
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

        abschlag = 0
        for brand1, brand2 in self._leistungsabschlag:
            y_val = solution.get(self._y[(brand1, brand2)].name, 0)
            if y_val > 0.5:
                gain_1 = sum(
                    self._weights_values[brand1][facing][1]
                    * solution.get(self._x[(brand1, facing)].name, 0)
                    for facing in range(self._num_facings_per_brand[brand1])
                )
                gain_2 = sum(
                    self._weights_values[brand2][facing][1]
                    * solution.get(self._x[(brand2, facing)].name, 0)
                    for facing in range(self._num_facings_per_brand[brand2])
                )
                abschlag += self._leistungsabschlag[(brand1, brand2)] * (
                    gain_1 + gain_2
                )

        interpretation["abschlag"] = abschlag
        interpretation["final_profit"] = (
            interpretation["profit"] - interpretation["abschlag"]
        )

        infeasiblity_information = ""
        return status, explanation, interpretation, infeasiblity_information

    def get_problem_value(self, solution: dict) -> float:
        if solution is None:
            warnings.warn(
                "Warning: Solution is infeasible. No corresponding CQM value existing."
            )
            return None

        try:
            if not self.cqm.check_feasible(solution):
                warnings.warn(
                    "Warning: Solution is infeasible. No corresponding MIP value existing."
                )
        except Exception:
            pass

        return -self.cqm.objective.energy(solution)
