from abc import abstractmethod

import gurobipy as gp

from qubo_library.model.problem import Problem
from qubo_library.enums.modelnames import MIPModelName

class MIPModel(Problem):
    """Abstract class for MIP Models."""

    @property
    def mip_model_name(self) -> MIPModelName:
        """
        Return name of the MIP model.

        Returns
        -------
        MIPModelName
            Name of the MIP model.
        """        
        
        return self._mip_model_name

    @property
    def model_instance_id(self) -> str:
        """
        Return the instance_id of the model

        Returns
        -------
        str
            Name of the model.
        """        
        
        return self._model_instance_id
    
    @property
    def mip(self) -> gp.Model:
        """
        Return the gp model object.

        Returns
        -------
        gp.Model
            The gurobipy Model object.
        """        
        
        return self._mip

    @property
    def num_mip_variables(self) -> int:
        """
        Return the number of variables of the MIP.

        Returns
        -------
        int
            The number of variables, i.e. the size of the problem.
        """      
          
        return self._num_variables
    

