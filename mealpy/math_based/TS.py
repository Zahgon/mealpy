#!/usr/bin/env python

import numpy as np
from mealpy.optimizer import Optimizer


class OriginalTS(Optimizer):

    def __init__(self, epoch: int = 10000, pop_size: int = 2, tabu_size: int = 5,
                 neighbour_size: int = 10, perturbation_scale: float = 0.05, **kwargs: object) -> None:
        """
        Args:
            epoch (int): maximum number of iterations, default = 10000
            pop_size (int): number of population size. **This is not an official parameter**. So default = 2.
            tabu_size (int): Maximum size of the tabu list.
            neighbour_size (int): Size of the neighborhood for generating candidate solutions, Default: 10
            perturbation_scale (float): Scale of the perturbations for generating candidate solutions. default = 0.05
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [2, 10000])
        self.tabu_size = self.validator.check_int("tabu_size", tabu_size, [2, 10000])
        self.neighbour_size = self.validator.check_int("neighbour_size", neighbour_size, [2, 10000])
        self.perturbation_scale = self.validator.check_float("perturbation_scale", perturbation_scale, (0, 100))
        self.set_parameters(["epoch", "pop_size", "tabu_size", "neighbour_size", "perturbation_scale"])
        self.sort_flag = False

    def before_main_loop(self):
        self.x = self.g_best.solution.copy()
        self.tabu_list = []
        self.pop = []

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        candidates = self.generator.normal(loc=self.x, scale=self.perturbation_scale, size=(self.neighbour_size, self.problem.n_dims))
        list_candidates = []
        for candidate in candidates:
            pos_new = self.correct_solution(candidate)
            if np.allclose(pos_new, self.x):
                continue
            if tuple(pos_new) in self.tabu_list:
                continue
            agent = self.generate_empty_agent(pos_new)
            list_candidates.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                list_candidates[-1].target = self.get_target(pos_new)
        list_candidates = self.update_target_for_population(list_candidates)
        best_candidate = self.get_best_agent(list_candidates, self.problem.minmax)
        self.x = best_candidate.solution
        self.tabu_list.append(tuple(self.x))
        self.pop.append(best_candidate)
        if len(self.tabu_list) > self.tabu_size:
            self.tabu_list.pop(0)
            self.pop.pop(0)
