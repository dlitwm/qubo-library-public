import numpy as np
from qubo_library.enums.problemnames import ProblemName
from qubo_library.enums.parameters import GeneralQUBOParameter
from qubo_library.model.problem import Problem


class GeneralQUBOProblem(Problem):
    """ Class for General QUBO Problem.

    """    
    def __init__(self, qubo_matrix: str|np.ndarray, problem_instance_id: str|None=None):

        # Basic Data
        self._problem_name = ProblemName.GENERALQUBOPROBLEM
        self._problem_instance_id = problem_instance_id

        
        # Model Data
        self._qubo_matrix = qubo_matrix
        self._model_parameters = {
            GeneralQUBOParameter.QUBOMATRIX.value: self._qubo_matrix
            }