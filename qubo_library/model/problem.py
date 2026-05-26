from abc import abstractmethod

from qubo_library.enums.problemnames import ProblemName

class Problem:
    """Super class for Problems."""

    @property
    def problem_name(self) -> ProblemName:
        """
        Return name of the problem.

        Returns
        -------
        ProblemName
            Name of the problem.
        """        
        
        return self._problem_name

    @property
    def problem_instance_id(self) -> str:
        """
        Return the instance_id of the problem

        Returns
        -------
        str
            Name of the problem.
        """        
        
        return self._problem_instance_id

    
    @property
    def problem_parameters(self) -> dict:
        """
        Return the problem parameter dictionary.

        Returns
        -------
        dict
            A dictionary that contains all data to build the problem instance, which is problem specific.
        """      
          
        return self._model_parameters
