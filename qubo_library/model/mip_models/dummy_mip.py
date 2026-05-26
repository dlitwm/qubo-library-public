import pyomo.environ as pyo

from qubo_library.enums.modelnames import MIPModelName
from qubo_library.model.dummy_problem import DummyProblem
from qubo_library.model.mip_models.mip_model import MIPModel


class DummyMIPModel(MIPModel, DummyProblem):
    """
    Class for a dummy MIP model.
    """ 

    def __init__(self, dummy_parameter_0, dummy_parameter_1, problem_instance_id: str=None, model_instance_id: str=None):
        """ __init__ for the DummyMIPModel class.

        Parameters
        ----------
        dummy_parameter_0 : _type_
            _description_
        dummy_parameter_1 : _type_
            _description_
        problem_instance_id : str, optional
            _description_, by default None
        model_instance_id : str, optional
            _description_, by default None
        """        

        #Basic Data
        self._mip_model_name = MIPModelName.DUMMYMIP
        self._model_name = MIPModelName.DUMMYMIP
        self._model_instance_id = model_instance_id
        super().__init__(dummy_parameter_0=dummy_parameter_0, 
                         dummy_parameter_1=dummy_parameter_1, 
                         problem_instance_id=problem_instance_id)
        
        # Variables
        self._x = None
        self._num_variables = 0
        
        # MIP
        self._mip = pyo.ConcreteModel()
        
        # Building
        self._init_variable_space()
        self._create_mip()

    def _init_variable_space(self) -> None:
        """
        Set the variables for the MIP. 
        """        

        self._x = None  
        
    def _create_mip(self) -> None:
        """
        Add constraints and objective function to model.
        """ 
        
        print(f"Create {self.mip_model_name.value} model and setting constraints...")

        self._add_dummy_constraint()
        self._set_objective()

    def _add_dummy_constraint(self) -> None:
        """
        A dummy constraint
        """         
        pass
        


    def _set_objective(self) -> None:
        """
        The objective function
        """    
        pass

    def interpret(self, solution: dict|None) -> dict:
        """
        Interpret a solution in terms of the Problem solved.

        """     
        pass
