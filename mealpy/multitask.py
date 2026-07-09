#!/usr/bin/env python

from typing import Union, List, Tuple
import pandas as pd
from pathlib import Path
from mealpy.optimizer import Optimizer
from mealpy.utils.validator import Validator
from functools import partial
import concurrent.futures as parallel
from copy import deepcopy
import os


class Multitask:
    def __init__(self, algorithms: Union[List, Tuple] = None, problems: Union[List, Tuple] = None,
                 terminations: Union[List, Tuple] = None, modes: Union[List, Tuple] = None, n_workers: int = None, **kwargs: object) -> None:
        self.__set_keyword_arguments(kwargs)
        self.validator = Validator(log_to="console", log_file=None)
        self.algorithms = self.validator.check_list_tuple("algorithms", algorithms, "Optimizer")
        self.problems = self.validator.check_list_tuple("problems", problems, "Problem")
        self.n_algorithms = len(self.algorithms)
        self.m_problems = len(self.problems)
        self.terminations = self.check_input("terminations", terminations, "Termination")
        self.modes = self.check_input("modes", modes, "str (thread, process, single, swarm)")
        self.n_workers = n_workers






    def __run__(self, id_trial, optimizer, problem, termination=None, mode="single"):
        g_best = optimizer.solve(problem, mode=mode, termination=termination, n_workers=self.n_workers)
        return {
            "id_trial": id_trial,
            "best_fitness": g_best.target.fitness,
            "convergence": optimizer.history.list_global_best_fit,
            "problem_name": optimizer.problem.get_name()
        }

    def execute(self, n_trials: int = 2, n_jobs: int = None, save_path: str = "history",
                save_as: str = "csv", save_convergence: bool = False, verbose: bool = False) -> None:
        """Execute multitask utility.

        Args:
            n_trials (int): Number of repetitions
            n_jobs (int, None): Number of processes will be used to speed up the computation (<=1 or None: sequential, >=2: parallel)
            save_path (str): The path to the folder that hold results
            save_as (str): Saved file type (e.g. dataframe, json, csv) (default: "csv")
            save_convergence (bool): Save the error (convergence/fitness) during generations (default: False)
            verbose (bool): Switch for verbose logging (default: False)

        Raises:
            TypeError: Raises TypeError if export type is not supported

        """
        n_trials = self.validator.check_int("n_trials", n_trials, [1, 100000])
        n_processors = None
        if (n_jobs is not None) and (n_jobs >= 1):
            n_processors = self.validator.check_int("n_jobs", n_jobs, [2, min(61, os.cpu_count() - 1)])

        save_as = self.validator.check_str("save_as", save_as, ["csv", "json", "dataframe"])
        export_function = getattr(self, f"export_to_{save_as}")

        for id_optimizer, optimizer in enumerate(self.algorithms):
            if not isinstance(optimizer, Optimizer):
                print(f"Model: {id_optimizer+1} is not an instance of Optimizer class.")
                continue

            path_best_fit = f"{save_path}/best_fit"
            path_convergence = f"{save_path}/convergence/{optimizer.get_name()}"
            Path(path_best_fit).mkdir(parents=True, exist_ok=True)
            Path(path_convergence).mkdir(parents=True, exist_ok=True)

            best_fit_optimizer_results = {}
            for id_prob, problem in enumerate(self.problems):
                term = None
                if self.terminations is not None:
                    term = self.terminations[id_optimizer][id_prob]

                mode = "single"
                if self.modes is not None:
                    mode = self.modes[id_optimizer][id_prob]

                convergence_trials = {}
                best_fit_trials = []
                trial_list = list(range(1, n_trials+1))

                if n_processors is not None:
                    with parallel.ProcessPoolExecutor(n_processors) as executor:
                        list_results = executor.map(partial(self.__run__, optimizer=optimizer, problem=problem, termination=term, mode=mode), trial_list)
                        for result in list_results:
                            convergence_trials[f"trial_{result['id_trial']}"] = result['convergence']
                            best_fit_trials.append(result['best_fitness'])
                            if verbose:
                                print(f"Solving problem: {result['problem_name']} using algorithm: {optimizer.get_name()}, on the: {result['id_trial']} trial")
                else:
                    for idx in trial_list:
                        result = self.__run__(idx, optimizer, problem, termination=term, mode=mode)
                        convergence_trials[f"trial_{result['id_trial']}"] = result['convergence']
                        best_fit_trials.append(result['best_fitness'])
                        if verbose:
                            print(f"Solving problem: {result['problem_name']} using algorithm: {optimizer.get_name()}, on the: {result['id_trial']} trial")

                best_fit_optimizer_results[result['problem_name']] = best_fit_trials
                if save_convergence:
                    max_length = max([len(col) for col in convergence_trials.values()])
                    for kk, vv in convergence_trials.items():
                        convergence_trials[kk] = list(vv) + [float('nan')] * (max_length - len(vv))
                    df1 = pd.DataFrame(convergence_trials)
                    export_function(df1, f"{path_convergence}/{result['problem_name']}_convergence")

            df2 = pd.DataFrame(best_fit_optimizer_results)
            export_function(df2, f"{path_best_fit}/{optimizer.get_name()}_best_fit")
