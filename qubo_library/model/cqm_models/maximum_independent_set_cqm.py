# TODO implement CQM model functionality
from dimod import CQM, Binary
import numpy as np
from yaml import warnings
from qubo_library.model.maximum_independent_set_problem import MaximumIndependentSetProblem
from qubo_library.model.cqm_models.cqm_model import CQMModel
from qubo_library.enums.modelnames import CQMModelName, ModelName
from qubo_library.solve.cqm_solvers.leap_hybrid_cqm_solver import LeapHybridCQMSolver

class MaximumIndependentSetCQMModel(CQMModel, MaximumIndependentSetProblem):
    """
    Class for maximum independent set CQM model. An independent set problem is stated as follows. Given a
    Graph G = (V, E), chose maximal subset U of nodes V in size such that no two nodes in U are connected by an edge 
    in E.
    """  

    def __init__(self, adjacency_matrix: np.ndarray, node_weights: np.ndarray|None = None, problem_instance_id: str|None=None, model_instance_id: str|None=None):
        """
        __init__ for the MaximumIndependentSetQUBOModel class.

        Parameters
        ----------
        adjacency_matrix : np.array
            Adjacency matrix for graph G.
        penalty_factors : Sequence[int], optional
            Penalty factors for the QUBO model to balance the penalty terms.
        problem_instance_id : str, optional
            ID (hash) of the Problem, by default None
        model_instance_id : str, optional
            ID (hash) of the QuboModel, by default None
        """        
        
        # Basic Data
        self._model_instance_id = model_instance_id
        self._cqm_model_name = CQMModelName.MAXIMUMINDEPENDENTSETCQM
        self._model_name = CQMModelName.MAXIMUMINDEPENDENTSETCQM
        if node_weights is None:
            node_weights = [1 for _ in range(len(adjacency_matrix))]
        super().__init__(adjacency_matrix=adjacency_matrix, 
                         node_weights=node_weights, 
                         problem_instance_id=problem_instance_id)

        # Variables
        self._x = dict()
        self._num_variables = 0
        self._init_variable_space()
        
        # CQM Model
        self._cqm = CQM()

        # Constraints and Objective
        self._create_cqm()

    def _init_variable_space(self) -> None:
        """
        Set the variables for the CQM. MIS variable x[i] = 1 iff node i is contained in the independent set.
        """

        for i in range(self._num_nodes):
            self._x[i] = Binary(f"x_{i}")
            self._num_variables += 1

    def _create_cqm(self) -> None:

        print(f"Create {self.cqm_model_name.value} model and setting constraints...")
        self._add_constraints_independency()
        self._set_objective()

    def _add_constraints_independency(self) -> None:
        """
        Assert that the independency constraint holds, i. e. that no two nodes that are connected via some edge are
        contained in the independent set.
        """        
        for i in range(self._num_nodes):
            for j in range(i+1, self._num_nodes):
                if self._adjacency_matrix[i, j] > 0:
                    self._cqm.add_constraint(self._x[i] + self._x[j] <= 1, label=f"independency_{i}_{j}")


    def _set_objective(self) -> None:
        """
        The objective function, which is the number of nodes in the independent set.
        """    
        self._cqm.set_objective(-sum(self._x[i]*self._node_weights[i] for i in range(self._num_nodes)))

    def evaluate(self, solution: dict) -> float:
        """
        Evaluate a solution on the objective.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        float
            The value of the solution on the objective.
        """        
        return self.cqm.objective.energy(solution)

    def interpret(self, solution: dict|None) -> dict:
        """
        Interpret a solution in terms of the Maximum Independent Set Problem. The solution is subset of the nodes s.t. no two nodes are connected by some edge.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        dict
            Readable information about the solution.
        """     
        explanation = "The solution is a subset 'set' of the nodes s.t. no two nodes are connected by some edge. Each entry is a pair (n, w), where n is the index of the node and w its weight"
        explanation += "\n The value is the number of nodes in 'set' in the unweighted case or the sum of the node weights in 'set' in the weighted case."

        if solution is not None:
            status = "Solution is FEASIBLE"

            interpretation = {"set": [], "value": 0}
            for i in range(self._num_nodes):
                if solution[str(self._x[i]).split("'")[1]] == 1:
                    interpretation["set"].append((i, self._node_weights[i]))
                    interpretation["value"] += self._node_weights[i]
        else:
            status = "Solution is INFEASIBLE"
            interpretation = {}
        infeasiblity_information = ""
        return status, explanation, interpretation, infeasiblity_information
    
    def get_problem_value(self, solution: dict) -> float:
        """
        Return the evaluation on the corresponding CQM model. In this case, its the negation of
        the objective value.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        float
            The objective value as returned by the CQM for comparison.
        """

        if solution is not None:
            val = -self.cqm.objective.energy(solution)
        else:
            val = None
            warnings.warn("Warning: Solution is infeasible. No corresponding CQM value existing.")

        return val 
    

if __name__ == "__main__":
    # build a test instance
    adjacency_matrix = np.array([[0, 1, 1, 0, 0],
                                  [1, 0, 0, 1, 0],
                                  [1, 0, 0, 1, 1],
                                  [0, 1, 1, 0, 1],
                                  [0, 0, 1, 1, 0]])
    node_weights = [1, 1, 1, 1, 1]
    mis_cqm = MaximumIndependentSetCQMModel(adjacency_matrix, node_weights)

    leap_cqm_solver = LeapHybridCQMSolver(time_limit=5)
    solution = leap_cqm_solver.solve(mis_cqm)
    print("Solution: ", solution)
    print("Value: ", mis_cqm.get_problem_value(solution))
    pass