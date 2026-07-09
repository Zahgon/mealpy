#!/usr/bin/env python

import numpy as np
from mealpy.optimizer import Optimizer


class OriginalAFT(Optimizer):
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
        self.sort_flag = False

    def before_main_loop(self):
        self.pop_best = self.pop.copy()     # It is like local best positions like in PSO

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        Pp = 0.1 * np.log(2.75 * (epoch/ self.epoch) ** 0.1)

        Td = 2 * np.exp(-2 * (epoch / self.epoch) ** 2)

        random_followers = self.generator.integers(0, self.pop_size, size=self.pop_size)

        for idx in range(self.pop_size):
            if self.generator.random() >= 0.5:
                if self.generator.random() > Pp:
                    direction = np.sign(self.generator.random() - 0.5)
                    movement = (Td * (self.pop_best[idx].solution - self.pop[idx].solution) * self.generator.random() +
                                Td * (self.pop[idx].solution - self.pop_best[random_followers[idx]].solution) * self.generator.random())
                    pos_new = self.g_best.solution + movement * direction
                else:
                    pos_new = self.problem.lb + Td * (self.problem.ub - self.problem.lb) * self.generator.random(self.problem.n_dims)
            else:
                direction = np.sign(self.generator.random() - 0.5)
                movement = (Td * (self.pop_best[idx].solution - self.pop[idx].solution) * self.generator.random() +
                            Td * (self.pop[idx].solution - self.pop_best[random_followers[idx]].solution) * self.generator.random())
                pos_new = self.g_best.solution - movement * direction
            pos_new = self.correct_solution(pos_new)
            agent = self.generate_empty_agent(pos_new)
            self.pop[idx] = agent
            if self.mode not in self.AVAILABLE_MODES:
                self.pop[idx].target = self.get_target(pos_new)
        if self.mode in self.AVAILABLE_MODES:
            self.pop = self.update_target_for_population(self.pop)
            self.pop_best = self.greedy_selection_population(self.pop_best, self.pop, self.problem.minmax)
