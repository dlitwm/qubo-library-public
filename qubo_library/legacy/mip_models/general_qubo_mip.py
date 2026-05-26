import numpy as np

import gurobipy as gp
from gurobipy import GRB

from qubo_library.interface.util import coo_str_to_dense

from qubo_library.model.general_qubo_problem import GeneralQUBOProblem
from qubo_library.model.mip_models.mip_model import MIPModel
from qubo_library.enums.modelnames import MIPModelName



class GeneralQUBOMIPModel(MIPModel, GeneralQUBOProblem):
    """
    Class for a general QUBO MIP model. A general QUBO reads min x^T Q x where Q is a square matrix and x a binary vector.
    """  

    def __init__(self, qubo_matrix: str, problem_instance_id: str=None, model_instance_id: str=None):
        """
        __init__ for the GeneralQUBOMIPModel class.

        Parameters
        ----------
        qubo_matrix : str
            The qubo matrix Q in coo-formatted string.
        """         
        
        # Basic Data
        self._model_instance_id = model_instance_id
        self._mip_model_name = MIPModelName.GENERALQUBOMIP
        super().__init__(qubo_matrix, problem_instance_id)

        # QUBO
        self._Q = coo_str_to_dense(self._qubo_matrix)
        assert self._Q.shape[0] == self._Q.shape[1]
        self._num_qubo_variables = self._Q.shape[0]
        self._num_penalties = 0
        
        # Variables
        self._x = None
        self._num_variables = 0
        
        # MIP
        self._mip = gp.Model()
        
        # Building
        self._init_variable_space()
        self._create_mip()

    def _init_variable_space(self) -> None:
        """
        Set the variables for the MIP. Variable x[i] indicated whether node i is in set 0 or set 1. Variable y[i, j] is
        1 is edge (i, j) is in the cut, i. e. if x[i] != x[j].
        """        

        self._x = self._mip.addMVar(shape=self._num_qubo_variables, vtype=GRB.BINARY)
        self._num_variables = self._num_qubo_variables
        
    def _create_mip(self) -> None:
        """
        Add constraints and objective function to model.
        """ 
        
        print("Create mip model and setting constraints...")

        self._set_objective()


    def _set_objective(self) -> None:
        """
        The objective function, which is the sum of the weights between nodes in set 0 and nodes in set 1. 
        """    
            
        self._mip.setObjective(self._x @ self._Q @ self._x)

