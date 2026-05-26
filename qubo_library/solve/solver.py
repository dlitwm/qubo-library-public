from abc import abstractmethod
import json

from qubo_library.enums.solvernames import SolverName
from qubo_library.interface.json_serialize import JSONSerializer
class Solver:
    
    def __init__(self, solver_name: str, solver_type: str, **kwargs):
        
        self._name = solver_name
        if kwargs.get("title", None) is not None:
            self._title = kwargs.get("title")
        else:
            self._title = solver_name.value
            
        self._type = solver_type
        self._last_run_problem_instance_id = None        
        self._last_run_model_instance_id = None
        self._last_run_problem_name = None
        self._last_run_runtime = 0
        self._last_run_solution = None
        self._last_run_value = None
        self._last_run_information = {}
        self._params = {}

    @abstractmethod
    def solve(self):
        raise NotImplementedError(
            "Solver needs a solve method.")

    @property
    def name(self) -> SolverName:
        """
        Getter for name/ID of the solver.

        Returns
        -------
        SolverName
            Name of the solver.
        """        
        return self._name
    
    @property
    def title(self) -> str:
        """
        Getter for title of the solver. Used to show in plots.

        Returns
        -------
        str
            Title of the solver.
        """        
        return self._title

    @property
    def type(self) -> str:
        """
        Getter for type of the solver.

        Returns
        -------
        str
            Type of the solver.
        """        
        return self._type
            
    @property
    def last_run_runtime(self) -> float:
        """
        Getter for runtime of last run.

        Returns
        -------
        float
            Runtime of the last run.
        """        
        return self._last_run_runtime

    @property
    def last_run_solution(self) -> dict:
        """
        Getter for solution of last run.

        Returns
        -------
        dict
            The solution to the problem in the form {varname: value} where varname is the value of the variable
            and value in {0, 1} is its value.
        """        
        return self._last_run_solution
    
    @property
    def last_run_value(self) -> float:
        """
        Getter for objective value of last run.

        Returns
        -------
        float
            _description_
        """        
        return self._last_run_value
    
    @property
    def last_run_problem_instance_id(self) -> int:
        """
        Getter for the id of the problem instance of last run.

        Returns
        -------
        str
            problem instance id of the last run.
        """        
        return self._last_run_problem_instance_id

    @property
    def last_run_model_instance_id(self) -> int:
        """
        Getter for the id of the model instance of last run.

        Returns
        -------
        str
            Model instance id of the last run.
        """        
        return self._last_run_model_instance_id
    
    @property
    def last_run_model(self):
        """
        Getter for the model instance of last run.

        Returns
        -------
        QUBOModel or MIPModel
            Model instance of the last run.
        """        
        return self._last_run_model

    @property    
    def last_run_problem_name(self) -> str:
        """
        Getter for the problem name of the instance of last run.

        Returns
        -------
        str
            Problem name of the last run.
        """        
        return self._last_run_problem_name

    @property
    def last_run_solver_settings(self) -> dict:
        """
        Getter for the problem name of the instance of last run.

        Returns
        -------
        dict
            Solver settings of last run.
        """        
        return self._last_run_solver_settings
    
    @property
    def last_run_information(self) -> dict:
        """
        Getter for the further information of the instance of last run.

        Returns
        -------
        str
            Further information of last run.
        """        
        return self._last_run_information        
    
    @property
    def params(self) -> dict:
        """
        Getter for the parameters of the solver.

        Returns
        -------
        dict
            Parameters of the solver.
        """        
        return self._params
    
    def set_params(self, params: dict) -> None:
        """
        Setter for the parameters of the solver.

        Parameters
        ----------
        params : dict
            Parameters of the solver.
        """
        self._params = params
    
    def reset(self) -> None:
        """
        Reset Solver to initial state.
        """        
        
        self._last_run_problem_instance_id = None
        self._last_run_model_instance_id = None
        self._last_run_problem_name = None
        self._last_run_runtime = 0
        self._last_run_model = None
        self._last_run_solution = None
        self._last_run_value = None
        self._last_run_information = {}
        
    def dump_last_solution(self, path:str="qubo_library/", filename:str|None=None, number: int=0) -> None:
        """
        Dump the last computed solution to json dictionary.

        Parameters
        ----------
        path : str
            The path to the file
        filename : str, optional
            The filename, by default None, which results in the filename <model-instance-id>_<solvername>_sol
        """        
        if filename is None:
            filename = f"PID_{self.last_run_problem_instance_id}-MID_{self.last_run_model_instance_id}_{self.name}_sol_{number}"

        status, explanation, interpretation, infeasibility_information = self.last_run_model.interpret(self.last_run_solution)
        output= {"solution_status": status,
                 "solution_explanation": explanation,
                 "solution_interpretation": interpretation,
                 "solution_infeasibility_information": infeasibility_information,                
                 "solution": self.last_run_solution,
                 "value": self.last_run_value,
                 "runtime": self.last_run_runtime,
                 "problem_name": self.last_run_problem_name.value,
                 "problem_instance_id": self.last_run_problem_instance_id,
                 "model_instance_id": self.last_run_model_instance_id,
                 "solver_settings": self.last_run_solver_settings,
                 "information": self.last_run_information}

        with open(f'{path}/{filename}.json', "w+") as outfile:
            json.dump(output, outfile, indent=4, default=JSONSerializer.default)
            
        return filename