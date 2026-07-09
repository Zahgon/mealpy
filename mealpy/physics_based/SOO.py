#!/usr/bin/env python

import numpy as np
from mealpy.optimizer import Optimizer


class OriginalSOO(Optimizer):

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

    def initialize_variables(self):
        self.initial_period = 3

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        caf = 2 * np.pi / (self.initial_period + 0.001 * epoch)

        scaler = 2 * (1.0 -  epoch / self.epoch)

        pop_new = []
        for idx in range(self.pop_size):
            r1 = self.generator.random(size=self.problem.n_dims)
            r2 = self.generator.random(size=self.problem.n_dims)
            r3 = self.generator.random(size=self.problem.n_dims)

            osc1 = scaler * (caf * r1 - 1) *  (self.pop[idx].solution - np.abs(r1 * np.sin(r2) * np.abs(r3 * self.g_best.solution)))
            osc1_pos = self.g_best.solution - r1 * r3 * osc1
            osc2 = scaler * (caf * r1 - 1) * (self.pop[idx].solution - np.abs(r1 * np.cos(r2) * np.abs(r3 * self.g_best.solution)))
            osc2_pos = self.g_best.solution - r2 * r3 * osc2
            pos_new = r3 * (osc1_pos + osc2_pos) / 2
            pos_new = self.correct_solution(pos_new)
            agent = self.generate_empty_agent(pos_new)
            pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                agent.target = self.get_target(pos_new)
                self.pop[idx] = self.get_better_agent(agent, self.pop[idx], self.problem.minmax)
        if self.mode in self.AVAILABLE_MODES:
            pop_new = self.update_target_for_population(pop_new)
            self.pop = self.greedy_selection_population(self.pop, pop_new, self.problem.minmax)

        _, best3, _ = self.get_special_agents(self.pop, n_best=3, minmax=self.problem.minmax)

        for idx in range(self.pop_size):
            avg3 = np.mean([agent.solution for agent in best3], axis=0)

            r1, r2, r3 = self.generator.choice(list(set(range(self.pop_size)) - {idx}), size=3, replace=False)

            rf = self.generator.random()
            pos_new = avg3 + 0.5 * (np.sin(rf * np.pi) * (self.pop[r1].solution - self.pop[r2].solution) +
                                    np.cos((1 - rf) * np.pi) * (self.pop[r1].solution - self.pop[r3].solution))
            pos_new = np.where(self.generator.random(size=self.problem.n_dims) <= 0.5, pos_new, self.pop[idx].solution)
            pos_new = self.correct_solution(pos_new)
            agent = self.generate_empty_agent(pos_new)
            pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                agent.target = self.get_target(pos_new)
                self.pop[idx] = self.get_better_agent(agent, self.pop[idx], self.problem.minmax)
        if self.mode in self.AVAILABLE_MODES:
            pop_new = self.update_target_for_population(pop_new)
            self.pop = self.greedy_selection_population(self.pop, pop_new, self.problem.minmax)
