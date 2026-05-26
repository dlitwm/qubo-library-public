import shutil
from typing import Tuple

from qubo_library.enums.modelnames import CQMModelName, MIPModelName, ModelName, QUBOModelName
from qubo_library.enums.modelsolvermap import validate_selection
from qubo_library.solve.cqm_solvers.leap_hybrid_cqm_solver import LeapHybridCQMSolver
from qubo_library.solve.mip_solvers.gurobi_solver import GurobiSolver
from qubo_library.solve.qubo_solvers.dwave_quantum_solver import DWaveQuantumSolver
from qubo_library.solve.qubo_solvers.gurobi_qubo_solver import GurobiQUBOSolver
from qubo_library.solve.qubo_solvers.leap_hybrid_bqm_solver import LeapHybridBQMSolver
from qubo_library.solve.qubo_solvers.simulated_annealing_solver import SimulatedAnnealingSolver
from qubo_library.solve.qubo_solvers.qaoa_solver import QAOASolver
from qubo_library.solve.qubo_solvers.qaoa_backends import RymaxBackend
from qubo_library.solve.solver import Solver

from qubo_library.enums.solvernames import SolverName
from qubo_library.interface.importer import import_model
import json
import os

from qubo_library.enums.problemnames import ProblemName


def _get_solver_model_reruns(library: dict, solver: Solver, modelname: ModelName) -> int:
    if isinstance(modelname, MIPModelName):
        return 1
    if solver.name == SolverName.GUROBIQUBOSOLVER:
        return 1
    return int(library.get('num_reruns_qubo', 1))


def _expected_gurobi_log_path(path_solutions: str, model) -> str:
    return f"{path_solutions}/PID_{model.problem_instance_id}-MID_{model.model_instance_id}_GurobiLog"

def run_benchmark_on_library(
    problem_name: ProblemName,
    library_name: str,
    solver_model_list: list[Tuple[Solver, ModelName] | Solver],
    overwrite: bool = False,
    hard_overwrite: bool = False,
    interactive: bool = True,
    on_log=None,
    on_progress=None,
) -> None:
    """ Run a benchmark on a problem library and a list of solvers.

    Parameters
    ----------
    problem_name : ProblemName
        The (Enum) Name of the problem to be benchmarked.
    library_name : str
        The name of the library-folder, saved in data/usecases/<usecase>/Instances
    solver_model_list : list[Tuple[Solver, ModelName] | Solver]
        A list of Solvers.
    """

    def _log(msg: str) -> None:
        print(msg)
        if on_log is not None:
            try:
                on_log(str(msg) + "\n" if not str(msg).endswith("\n") else str(msg))
            except Exception:
                pass

    def _progress(done: int, total: int, msg: str = "") -> None:
        if on_progress is not None:
            try:
                on_progress(int(done), int(total), str(msg))
            except Exception:
                pass
    
    path_library = f"qubo_library/data/usecases/{problem_name.value}/Instances/{library_name}"
    path_solutions = f"qubo_library/data/usecases/{problem_name.value}/Solutions/{library_name}"

    assert os.path.exists(path_library), f"Library path {path_library} not existing."
    
    if not os.path.exists(path_solutions):
        os.makedirs(path_solutions, exist_ok=True)
        print(f"Created Solutions folder for library in {path_solutions}.")
        
    with open(f'{path_library}/{problem_name.value}_library.json', "r") as file:
        library = json.load(file)
        file.close()
    with open(f'{path_library}/{problem_name.value}_checklist.json', "r") as file:
        checklist = json.load(file)
        file.close()

    if hard_overwrite:
        _log("Hard overwrite enabled: cleaning solution artifacts and resetting checklist...")
        if os.path.exists(path_solutions):
            for entry in os.listdir(path_solutions):
                entry_path = os.path.join(path_solutions, entry)
                if os.path.isfile(entry_path):
                    os.remove(entry_path)
                elif os.path.isdir(entry_path):
                    shutil.rmtree(entry_path)
        for instance_key in checklist:
            checklist[instance_key]["solver_model_combinations_done"] = {}
        with open(f'{path_library}/{problem_name.value}_checklist.json', "w") as outfile:
            json.dump(checklist, outfile, indent=4)

    # Backward compatibility: older libraries may not contain "model_names".
    if "model_names" in library and library.get("model_names"):
        library_model_names = list(library["model_names"])
    else:
        library_model_names = []
        instance_ids = library.get("instance_ids", {})
        if instance_ids:
            first_key = next(iter(instance_ids.keys()))
            first_models = instance_ids[first_key].get("model_filenames", {})
            library_model_names = list(first_models.keys())
        _log(f"Library has no model_names field. Derived model names: {library_model_names}")

    if f"{problem_name.value}_solver_model_pairs.json" not in os.listdir(path_solutions):
        with open(f'{path_solutions}/{problem_name.value}_solver_model_pairs.json', "w+") as file:
            json.dump({}, file)
        solver_model_json = {}
    else:
        with open(f'{path_solutions}/{problem_name.value}_solver_model_pairs.json', "r") as file:
            solver_model_json = json.load(file)
            file.close()

    for solver_model_pair in solver_model_list:
        if (solver_model_pair[0].title, solver_model_pair[1].value) not in solver_model_json:
            solver_model_json.update({str((solver_model_pair[0].title, solver_model_pair[1].value)): {"solver": solver_model_pair[0].name.value, "solver_parameters": solver_model_pair[0].params, "model": solver_model_pair[1].value}})

    with open(f'{path_solutions}/{problem_name.value}_solver_model_pairs.json', "w") as file:
        json.dump(solver_model_json, file, indent=4)
        file.close()

    _log("\n--------------------------------------------------- ")
    _log(f"Running {problem_name.value} Benchmark.")
    _log(f"Total of {len(library['instance_ids'])} problems. ")
    _log(f"Solver Model Pairs: {[(solver.title, model.value) for solver, model in solver_model_list]} ")
    _log(f"{library['num_reruns_qubo']} reruns of QUBOs.")
    _log("Deterministic Gurobi MIP/QUBO runs are capped at 1; probabilistic solvers use num_reruns_qubo.")
    _log(f"Overwrite: {overwrite}")
    _log(f"Hard overwrite: {hard_overwrite}")
    _log("--------------------------------------------------- \n")
    if interactive:
        input("------    Press Enter to start Benchmark   ------- \n")

    # best-effort total run estimate (ignores skip due to existing solutions)
    total_runs_est = 0
    for solver, modelname in solver_model_list:
        total_runs_est += _get_solver_model_reruns(library, solver, modelname)
    total_runs_est *= len(library.get('instance_ids', {}))
    done_runs = 0
    _progress(done_runs, total_runs_est, "")
    num_instance = 1
    for key in library["instance_ids"]:
        
        _log(f"\n #--------- Running instance number {num_instance} of {len(library['instance_ids'])} ---------#\n")
        
        problem_filename = library["instance_ids"][key]['problem_filename']

        instance_model_filenames = library["instance_ids"][key].get("model_filenames", {})
        available_model_names = [m for m in library_model_names if m in instance_model_filenames]
        if len(available_model_names) == 0:
            available_model_names = list(instance_model_filenames.keys())

        for model_name in available_model_names:
            assert os.path.exists(f"{path_library}/{instance_model_filenames[model_name]}.json"), f"Model file {instance_model_filenames[model_name]}.json not found in library path {path_library}."
        model_filenames = [instance_model_filenames[model_name] for model_name in available_model_names]

        models = {}
        for model_filename in model_filenames:
            assert os.path.exists(f"{path_library}/{model_filename}.json"), f"Model file {model_filename}.json not found in library path {path_library}."
            model = import_model(problem_path=path_library,
                                    problem_filename=problem_filename,
                                    model_path=path_library,
                                    model_filename=model_filename)
            models[model.model_name.value] = model
                
        for solver, modelname in solver_model_list:
            
            # Check feasibility of combination (validate_selection raises on invalid pairs)
            try:
                validate_selection(problem=problem_name, model=modelname, solver=solver.name)
            except ValueError as exc:
                _log(f"Skipping invalid combination of {problem_name.value} with {solver.title} and {modelname.value}: {exc}")
                continue
            solver_title = solver.title
            pair_reruns = _get_solver_model_reruns(library, solver, modelname)
            runs_done = 0
            log_backfill_only = False
            model = models.get(modelname.value)
            
            if str((solver.title, modelname.value)) in checklist[key]["solver_model_combinations_done"] and not overwrite:
                runs_done = len(checklist[key]["solver_model_combinations_done"][str((solver.title, modelname.value))])
                if runs_done >= pair_reruns:
                    if solver.name in (SolverName.GUROBISOLVER, SolverName.GUROBIQUBOSOLVER) and model is not None:
                        expected_log_path = _expected_gurobi_log_path(path_solutions, model)
                        if not os.path.exists(expected_log_path):
                            _log(
                                f"Instance {key} already has solution files for {solver_title}, but the Gurobi log is missing. "
                                "Re-running once to backfill the log artifact."
                            )
                            log_backfill_only = True
                        else:
                            _log(f"Instance {key} already computed {pair_reruns} times with {solver_title}.")
                            continue
                    else:
                        _log(f"Instance {key} already computed {pair_reruns} times with {solver_title}.")
                        continue
            else:
                checklist[key]["solver_model_combinations_done"].update({str((solver.title, modelname.value)): []})
            total_runs = 1 if log_backfill_only else pair_reruns - runs_done
            
            _log("\n")
            
            for r in range(total_runs):
                run_label = f"Run {r+1} of {total_runs}"
                if log_backfill_only:
                    run_label += " (log backfill)"
                _log(f"Solving instance number {num_instance} with {solver_title} | {run_label}...")
                if model is None:
                    _log(f"Skipping {solver_title} on {modelname.value}: model not present in library {library_name}.")
                    break
                solver.solve(model)                    
                if not log_backfill_only:
                    filename = solver.dump_last_solution(
                        path=path_solutions,
                        filename=f"PID_{model.problem_instance_id}-MID_{model.model_instance_id}_{solver_title}_sol_{r+runs_done}",
                        number=r+runs_done,
                    )
                    checklist[key]["solver_model_combinations_done"][str((solver_title, modelname.value))].append(filename)
                    with open(f'{path_library}/{problem_name.value}_checklist.json', "w") as outfile:
                        json.dump(checklist, outfile, indent=4)

                done_runs += 1
                _progress(done_runs, total_runs_est, "")

                if solver.name == SolverName.GUROBISOLVER or solver.name == SolverName.GUROBIQUBOSOLVER:

                    shutil.copyfile(f"qubo_library/solve/mip/temp/PID_{model.problem_instance_id}-MID_{model.model_instance_id}_GurobiLog", 
                                f"{path_solutions}/PID_{model.problem_instance_id}-MID_{model.model_instance_id}_GurobiLog")
                solver.reset()
            # compute solution and dump

        num_instance += 1
    pass



if __name__=="__main__":


    #TODO hallo 
    #dwave_quantum_solver = DWaveQuantumSolver()
    gurobi_solver = GurobiSolver()
    #run_benchmark_on_library(ProblemName.MAXIMUMCUTPROBLEM, 'Library_0', [dwave_quantum_solver, gurobi_solver])

    leap_hybrid_solver = LeapHybridBQMSolver()
    dwave_quantum_solver = DWaveQuantumSolver()


    simulated_annealing_solver = SimulatedAnnealingSolver()
    simulated_annealing_solver_2 = SimulatedAnnealingSolver(title="TESTSA2")
    gurobi_solver = GurobiSolver()
    qaoa_solver = QAOASolver()
    gurobi_qubo_solver = GurobiQUBOSolver(title="TESTGUR")
    rymax_backend = RymaxBackend()
    qaoa_rymax = QAOASolver(backend=rymax_backend, title="QAOA_RYMAX", num_reps=3, num_shots=128)
    
    gurobi_solver = GurobiSolver()
    leaphybridcqmsolver = LeapHybridCQMSolver()
    leaphybridbqmsolver = LeapHybridBQMSolver()

    gurobi_solver.set_time_limit(120)
    leaphybridbqmsolver.set_time_limit(60)
    leaphybridcqmsolver.set_time_limit(60)

    solver_model_list = [(gurobi_solver, MIPModelName.VEHICLEROUTINGBINARYMIP),
                         (gurobi_solver, MIPModelName.VEHICLEROUTINGMIP),
                         (leaphybridbqmsolver, QUBOModelName.VEHICLEROUTINGQUBO),
                         (leaphybridcqmsolver, CQMModelName.VEHICLEROUTINGCQM)]
    run_benchmark_on_library(ProblemName.VEHICLEROUTINGPROBLEM, 'Library_1004', solver_model_list, overwrite=True)
    #run_benchmark_on_library(ProblemName.MAXIMUMCUTPROBLEM.value, 'Library_0', [qaoa_solver]) 
    #run_benchmark_on_library(ProblemName.MAXIMUMINDEPENDENTSETPROBLEM.value, 'Library_0', [qaoa_solver])
    #run_benchmark_on_library(ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM.value, 'Library_0', [qaoa_solver])
    #run_benchmark_on_library(ProblemName.VEHICLEROUTINGPROBLEM.value, 'Library_0', [qaoa_solver])
    #run_benchmark_on_library(ProblemName.GENERALQUBOPROBLEM.value, 'Library_0', [qaoa_solver])
    #run_benchmark_on_library(ProblemName.MAXIMUMCUTPROBLEM.value, 'Library_0', [leap_hybrid_solver, gurobi_solver, simulated_annealing_solver, dwave_quantum_solver, qaoa_solver, qaoa_rymax])
    #run_benchmark_on_library(ProblemName.MAXIMUMINDEPENDENTSETPROBLEM.value, 'Library_1234', [gurobi_solver, simulated_annealing_solver])
    #run_benchmark_on_library(ProblemName.PORTFOLIOOPTIMIZATIONPROBLEM.value, 'Library_0', [dwave_quantum_solver, gurobi_solver, simulated_annealing_solver, leap_hybrid_solver])
    #run_benchmark_on_library(ProblemName.MAXIMUMCUTPROBLEM.value, 'Library_10', [dwave_quantum_solver, simulated_annealing_solver, gurobi_solver, gurobi_qubo_solver])
    #run_benchmark_on_library(ProblemName.VEHICLEROUTINGPROBLEM.value, 'Library_10', [dwave_quantum_solver, simulated_annealing_solver, gurobi_solver, gurobi_qubo_solver])
  
    #run_benchmark_on_library(ProblemName.MAXIMUMCUTPROBLEM, 'Library_99', [gurobi_solver, simulated_annealing_solver, leap_hybrid_solver])
    #run_benchmark_on_library(ProblemName.VEHICLEROUTINGPROBLEM, 'Library_1', [dwave_quantum_solver, gurobi_solver, simulated_annealing_solver, leap_hybrid_solver])

    #dwave_quantum_solver = DWaveQuantumSolver()
    #dwave_quantum_prototype22 = DWaveQuantumPrototype22()
    #run_benchmark_on_library(ProblemName.MAXIMUMINDEPENDENTSETPROBLEM, 'Library_22', [dwave_quantum_solver, dwave_quantum_prototype22])

    #dwave_quantum_solver = DWaveQuantumSolver()
    #dwave_quantum_prototype22 = DWaveQuantumPrototype22()
    #run_benchmark_on_library(ProblemName.VEHICLEROUTINGPROBLEM, 'Library_0', [dwave_quantum_solver, gurobi_solver, simulated_annealing_solver, leap_hybrid_solver])

    #dwave_quantum_solver = DWaveQuantumSolver()
    #dwave_quantum_prototype22 = DWaveQuantumPrototype22()
    #run_benchmark_on_library(ProblemName.MAXIMUMCUTPROBLEM, 'Library_0', [dwave_quantum_solver, gurobi_solver, simulated_annealing_solver, leap_hybrid_solver])

    #dwave_quantum_solver = DWaveQuantumSolver()
    #dwave_quantum_prototype22 = DWaveQuantumPrototype22()
    #run_benchmark_on_library(ProblemName.MAXIMUMINDEPENDENTSETPROBLEM, 'Library_221', [dwave_quantum_solver, dwave_quantum_prototype22])



