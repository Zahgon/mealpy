#!/usr/bin/env python

import numpy as np
from mealpy.optimizer import Optimizer


class OriginalWarSO(Optimizer):

    def __init__(self, epoch: int = 10000, pop_size: int = 100, rr: float = 0.1, **kwargs: object) -> None:
        """
        Args:
            epoch (int): maximum number of iterations, default = 10000
            pop_size (int): number of population size, default = 100
            rr (float): the probability of switching position updating, default=0.1
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.rr = self.validator.check_float("rr", rr, (0.0, 1.0))
        self.set_parameters(["epoch", "pop_size", "rr"])
        self.is_parallelizable = False
        self.sort_flag = False

    def initialize_variables(self):
        self.wl = 2 * np.ones(self.pop_size)
        self.wg = np.zeros(self.pop_size)

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        pop_sorted, indices = self.get_sorted_population(self.pop, self.problem.minmax, return_index=True)
        self.wl = self.wl[indices]
        self.wg = self.wg[indices]
        com = self.generator.permutation(self.pop_size)
        for idx in range(0, self.pop_size):
            r1 = self.generator.random()
            if r1 < self.rr:
                pos_new = 2*r1*(self.g_best.solution - self.pop[com[idx]].solution) + \
                          self.wl[idx]*self.generator.random()*(pop_sorted[idx].solution - self.pop[idx].solution)
            else:
                pos_new = 2*r1*(pop_sorted[idx].solution - self.g_best.solution) + \
                          self.generator.random() * (self.wl[idx] * self.g_best.solution - self.pop[idx].solution)
            pos_new = self.correct_solution(pos_new)
            agent = self.generate_agent(pos_new)
            if self.compare_target(agent.target, self.pop[idx].target, self.problem.minmax):
                self.pop[idx] = agent
                self.wg[idx] += 1
                self.wl[idx] = 1 * self.wl[idx] * (1 - self.wg[idx] / self.epoch)**2
