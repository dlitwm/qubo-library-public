from dwave.system import DWaveSampler, EmbeddingComposite
from dwave.samplers import SteepestDescentSolver
from qubo_library.model.qubo_models.qubo_model import QUBOModel
import time

from qubo_library.solve.solver import Solver
from qubo_library.enums.solvernames import SolverName

class DWaveQuantumSolver(Solver):
    """
    Solves a QuboModel with DWaves Quantum Device, Version 6.3 with Pegasus Architecture.
    """   

    def __init__(self, **kwargs):

        super().__init__(solver_name=SolverName.DWAVEQUANTUMSOLVER, solver_type='QUBO', title=kwargs.get('title', None))
        
        self._num_reads = kwargs.get('num_reads', 100)
        self._chain_strength = kwargs.get('chain_strength', None)
        self._bias_chain_strength = kwargs.get('bias_chain_strength', True)
        self._error_correction = kwargs.get('error_correction', True)
        with open("qubo_library\\data\\admin\\dwave_token", 'r') as file:
            token = file.read()
        self._sampler_name = kwargs.get('sampler_name', 'Advantage_system6.4')
        self._sampler = DWaveSampler(token=token, solver=self._sampler_name)
        self._error_correction_sampler = SteepestDescentSolver()
        self._embedding = EmbeddingComposite(self._sampler)
        self._params = {
            "num_reads": self.num_reads,
            "sampler": self._sampler_name,
            "chain_strength": self._chain_strength,
            "bias_chain_strength": self._bias_chain_strength,
            "error_correction": self._error_correction,
        }
        self.set_params(self._params)

    def solve(self, model: QUBOModel):
        """
        Solve method of solver.

        Parameters
        ----------
        model : QuboModel
            The model to be solved.

        Returns
        -------
        dict
            The solution to the problem in the form {varname: value} where varname is the value of the variable
            and value in {0, 1} is its value.
        """        

        self._last_run_problem_instance_id = model.problem_instance_id
        self._last_run_model_instance_id = model.model_instance_id
        self._last_run_model = model
        self._last_run_problem_name = model.problem_name

        if self.num_reads is None:
            self.num_reads = model.num_qubo_variables * 10
        chain_strength = self._chain_strength
        if chain_strength is None and self._bias_chain_strength:
            max_bias = max((abs(bias) for bias in model.bqm.quadratic.values()), default=1.0)
            chain_strength = max_bias * 2.5
        self._last_run_solver_settings = {
            "num_reads": self.num_reads,
            "chain_strength": chain_strength,
            "bias_chain_strength": self._bias_chain_strength,
            "error_correction": self._error_correction,
        }

        print("\n----------------------------------------------------------------------------- ")
        print(f"Running DWave Quantum AS {self._sampler_name} | {model.problem_name} | {model.num_qubo_variables} Variables  \n \
              Solver Settings: {self.num_reads} num reads | chain_strength={chain_strength} | bias_chain_strength={self._bias_chain_strength} | error_correction={self._error_correction}")
        print("----------------------------------------------------------------------------- \n")
                
        tic = time.perf_counter()
        sample_kwargs = {"bqm": model.bqm, "num_reads": self.num_reads}
        if chain_strength is not None:
            sample_kwargs["chain_strength"] = chain_strength
        response_dwave = self._embedding.sample(**sample_kwargs)
        if self._error_correction:
            response = self._error_correction_sampler.sample(
                model.bqm,
                initial_states={var: int(response_dwave.first.sample[var]) for var in response_dwave.first.sample},
            )
        else:
            response = response_dwave
        self._last_run_runtime = time.perf_counter() - tic 
        self._last_run_information.update({"timing": response_dwave.info['timing']})
        if self._error_correction:
            self._last_run_information.update({"timing_error_correction": response.info.get('timing', {})})
            self._last_run_information.update({"solution_value_dwave": response_dwave.first.energy})
            self._last_run_information.update({"solution_value_after_error_correction": response.first.energy})
        self._last_run_information.update({"chain_strength": chain_strength})
        self._last_run_solution = {varname: int(response.first.sample[varname]) 
                                   for varname in response.first.sample}
        self._last_run_value, self._last_run_penalty_values = model.evaluate(self._last_run_solution)
        self._last_run_value = response.first.energy
        self._last_run_problem_value = model.get_problem_value(self._last_run_solution)
        self._last_run_information.update({"problem_value": self._last_run_problem_value,  
                                           "penalty_values": self._last_run_penalty_values})

        return self._last_run_solution

    
    @property
    def num_reads(self):
        """
        Getter for num_reads parameter.

        Returns
        -------
        int
            _description_
        """        
        return self._num_reads

    @num_reads.setter
    def num_reads(self, num_reads: int):
        self._num_reads = num_reads

    def set_num_reads(self, num_reads: int):
        """
        Setter for num_reads parameter.

        Parameters
        ----------
        num_reads : int
            _description_
        """        
        self.num_reads = num_reads

    @property
    def chain_strength(self):
        return self._chain_strength

    @chain_strength.setter
    def chain_strength(self, chain_strength):
        self._chain_strength = chain_strength

    def set_chain_strength(self, chain_strength):
        self.chain_strength = chain_strength

    @property
    def error_correction(self):
        return self._error_correction

    @error_correction.setter
    def error_correction(self, error_correction: bool):
        self._error_correction = error_correction

    def set_error_correction(self, error_correction: bool):
        self.error_correction = error_correction
            

