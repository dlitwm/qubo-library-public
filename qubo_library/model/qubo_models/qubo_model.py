from abc import abstractmethod
from typing import Sequence
from dimod import BinaryQuadraticModel

from qubo_library.enums.modelnames import QUBOModelName
from qubo_library.model.model import Model
from qubo_library.model.problem import Problem


class QUBOModel(Problem, Model):
    """Abstract class for Qubo Models."""

    @abstractmethod
    def evaluate(self):
        raise NotImplementedError(
            "QuboModel needs an evaluate method.")

    @abstractmethod
    def get_problem_value(self):
        raise NotImplementedError(
            "QuboModel needs an get_problem_value method.")
        
    @abstractmethod
    def interpret(self):
        raise NotImplementedError(
            "QuboModel needs an interpret method.")


    def evaluate(self, solution: dict) -> float:
        """
        Evaluate a solution on the objective and penalties separately.

        Parameters
        ----------
        solution : dict
            A solution in the form of {varname: value}, where value in {0, 1}.

        Returns
        -------
        float
            The value of the solution on the objective and the penalties separately.
        """        
        return self._objective.energy(solution), [self._penalties[i].energy(solution) 
                                                   for i in range(len(self._penalties))]
    
    @property
    def qubo_model_name(self) -> QUBOModelName:
        """
        Return name of the QUBO model.

        Returns
        -------
        QUBOModelName
            Name of the QUBO model.
        """   
             
        return self._qubo_model_name
    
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
    def bqm(self) -> BinaryQuadraticModel:
        """
        Return the BinaryQuadraticModel object.

        Returns
        -------
        BinaryQuadraticModel
            The BinaryQuadraticModel object. This datatype is needed to solve with dwave or neal solvers and is
            the object the actual qubo data is stored in.
        """        
        
        return self._bqm

    @property
    def penalty_factors(self) -> Sequence:
        """
        Return the penalty_factors.

        Returns
        -------
        Sequence
            The penalty factors of the qubo term.
        """        
        
        return self._penalty_factors

    @property
    def num_penalties(self) -> int:
        """
        Return the number of penalty terms.

        Returns
        -------
        int
            The number of penalties of the qubo.
        """        
        
        return len(self._penalty_factors)    
    @property
    def qubo_constant(self) -> float:
        """
        Return the QUBO constant.

        Returns
        -------
        float
            The QUBO constant. When building a QUBO matrix Q out of a quadratic function f one has f(x) = x*Q*x+c, 
            where c is the qubo constant.
        """      
          
        return self._qubo_constant
    
    @property
    def num_qubo_variables(self) -> int:
        """
        Return the number of variables of the QUBO.

        Returns
        -------
        int
            The number of variables, i.e. the size of the problem.
        """      
          
        return self._num_variables
    



