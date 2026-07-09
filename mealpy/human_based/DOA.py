#!/usr/bin/env python

import numpy as np
from mealpy.optimizer import Optimizer


class OriginalDOA(Optimizer):

    def __init__(self, epoch: int = 10000, pop_size: int = 100, **kwargs: object) -> None:
        """
        Args:
            epoch (int): maximum number of iterations, default = 10000
            pop_size (int): number of population size, default = 100
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.set_parameters(["epoch", "pop_size"])

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        exploration_end = int(9 * self.epoch / 10)
        if epoch <= exploration_end:
            pop_new = []
            for m in range(5):
                aa = max(1, np.ceil(self.problem.n_dims / 8 / (m + 1)))
                bb = np.ceil(self.problem.n_dims / 3 / (m + 1)) + 1
                kk = self.generator.integers(aa, bb)
                group_start = int((m / 5) * self.pop_size)
                group_end = int(((m + 1) / 5) * self.pop_size)
                pbest = self.get_best_agent(self.pop[group_start:group_end], self.problem.minmax)

                for idx in range(group_start, group_end):
                    pos_new = pbest.solution.copy()
                    in_indices = self.generator.choice(self.problem.n_dims, size=kk, replace=False)
                    if self.generator.random() < 0.9:
                        cos_term = (np.cos((epoch + self.epoch / 10) * np.pi / self.epoch) + 1) / 2
                        for jdx in in_indices:
                            pos_new[jdx] = pbest.solution[jdx] + (self.generator.random() * (self.problem.ub[jdx] - self.problem.lb[jdx]) + self.problem.lb[jdx]) * cos_term
                            if pos_new[jdx] > self.problem.ub[jdx] or pos_new[jdx] < self.problem.lb[jdx]:
                                if self.problem.n_dims > 15:    # For high-dimensional problems
                                    rdx = self.generator.choice(list(set(range(self.pop_size)) - {idx}))
                                    pos_new[jdx] = self.pop[rdx].solution[jdx]
                                else:   # For low-dimensional problems
                                    pos_new[jdx] = self.generator.random() * (self.problem.ub[jdx] - self.problem.lb[jdx]) + self.problem.lb[jdx]
                    else:   # Alternative update strategy
                        for jdx in in_indices:
                            rdx = self.generator.choice(list(set(range(self.pop_size)) - {idx}))
                            pos_new[jdx] = self.pop[rdx].solution[jdx]
                    pos_new = self.correct_solution(pos_new)
                    agent = self.generate_empty_agent(pos_new)
                    pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                for idx in range(self.pop_size):
                    pop_new[idx].target = self.get_target(pop_new[idx].solution)
            pop_new = self.update_target_for_population(pop_new)
            self.pop = pop_new
        else:   # Exploitation phase (last 10% of iterations)
            pop_new = []
            for idx in range(self.pop_size):
                km = max(2, int(np.ceil(self.problem.n_dims / 3)))
                k = self.generator.integers(2, km + 1)
                in_indices = self.generator.choice(self.problem.n_dims, size=k, replace=False)
                pos_new = self.g_best.solution.copy()
                for jdx in in_indices:
                    cos_term = (np.cos(epoch * np.pi / self.epoch) + 1) / 2
                    pos_new[jdx] = pos_new[jdx] + (self.generator.random() * (self.problem.ub[idx] - self.problem.lb[idx]) + self.problem.lb[idx]) * cos_term
                    if pos_new[jdx] > self.problem.ub[jdx] or pos_new[jdx] < self.problem.lb[jdx]:
                        if self.problem.n_dims > 15:
                            rdx = self.generator.choice(list(set(range(self.pop_size)) - {idx}))
                            pos_new[jdx] = self.pop[rdx].solution[jdx]
                        else:
                            pos_new[jdx] = self.generator.random() * (self.problem.ub[jdx] - self.problem.lb[jdx]) + self.problem.lb[jdx]
                pos_new = self.correct_solution(pos_new)
                agent = self.generate_empty_agent(pos_new)
                pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                for idx in range(self.pop_size):
                    pop_new[idx].target = self.get_target(pop_new[idx].solution)
            pop_new = self.update_target_for_population(pop_new)
            self.pop = pop_new
