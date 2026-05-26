from abc import abstractmethod
import pyomo.environ as pyo

from qubo_library.enums.modelnames import MIPModelName
from qubo_library.model.model import Model
from qubo_library.model.problem import Problem


class MIPModel(Problem, Model):
    """Abstract class for MIP Models."""

    @abstractmethod
    def interpret(self):
        raise NotImplementedError(
            "MIPModel needs an interpret method.")
    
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
    def mip(self) -> pyo.ConcreteModel:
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
    

