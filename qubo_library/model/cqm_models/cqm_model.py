from abc import abstractmethod

from qubo_library.enums.modelnames import MIPModelName
from qubo_library.model.model import Model
from qubo_library.model.problem import Problem
from dimod import CQM

class CQMModel(Problem, Model):
    """Abstract class for CQM Models."""

    @abstractmethod
    def evaluate(self):
        raise NotImplementedError(
            "CQMModel needs an evaluate method.")

    @abstractmethod
    def get_problem_value(self):
        raise NotImplementedError(
            "CQMModel needs a get_problem_value method.")
    
    @abstractmethod
    def interpret(self):
        raise NotImplementedError(
            "CQMModel needs an interpret method.")
    
    @property
    def cqm_model_name(self) -> MIPModelName:
        """
        Return name of the CQM model.

        Returns
        -------
        CQMModelName
            Name of the CQM model.
        """        
        
        return self._cqm_model_name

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
    def cqm(self) -> CQM:
        """
        Return the cqm model object.

        Returns
        -------
        The CQM model object.
        """        
        
        return self._cqm

    @property
    def num_cqm_variables(self) -> int:
        """
        Return the number of variables of the CQM.

        Returns
        -------
        int
            The number of variables, i.e. the size of the problem.
        """      
          
        return self._num_variables
    

