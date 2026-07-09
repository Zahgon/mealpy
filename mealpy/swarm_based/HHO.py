#!/usr/bin/env python

import numpy as np
from mealpy.optimizer import Optimizer


class OriginalHHO(Optimizer):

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

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        pop_new = []
        for idx in range(0, self.pop_size):
            E0 = 2 * self.generator.uniform() - 1
            E = 2 * E0 * (1. - epoch * 1.0 / self.epoch)
            J = 2 * (1 - self.generator.uniform())

            if np.abs(E) >= 1:
                if self.generator.random() >= 0.5:  # perch based on other family members
                    X_rand = self.pop[self.generator.integers(0, self.pop_size)].solution.copy()
                    pos_new = X_rand - self.generator.uniform() * np.abs(X_rand - 2 * self.generator.uniform() * self.pop[idx].solution)
                else:  # perch on a random tall tree (random site inside group's home range)
                    X_m = np.mean([x.solution for x in self.pop])
                    pos_new = (self.g_best.solution - X_m) - self.generator.uniform() * \
                              (self.problem.lb + self.generator.uniform() * (self.problem.ub - self.problem.lb))
                pos_new = self.correct_solution(pos_new)
                agent = self.generate_empty_agent(pos_new)
                pop_new.append(agent)
            else:
                if (self.generator.random() >= 0.5):
                    delta_X = self.g_best.solution - self.pop[idx].solution
                    if np.abs(E) >= 0.5:  # Hard besiege Eq. (6) in paper
                        pos_new = delta_X - E * np.abs(J * self.g_best.solution - self.pop[idx].solution)
                    else:  # Soft besiege Eq. (4) in paper
                        pos_new = self.g_best.solution - E * np.abs(delta_X)
                    pos_new = self.correct_solution(pos_new)
                    agent = self.generate_empty_agent(pos_new)
                    pop_new.append(agent)
                else:
                    LF_D = self.get_levy_flight_step(beta=1.5, multiplier=0.01, case=-1)
                    if np.abs(E) >= 0.5:  # Soft besiege Eq. (10) in paper
                        Y = self.g_best.solution - E * np.abs(J * self.g_best.solution - self.pop[idx].solution)
                    else:  # Hard besiege Eq. (11) in paper
                        X_m = np.mean([x.solution for x in self.pop])
                        Y = self.g_best.solution - E * np.abs(J * self.g_best.solution - X_m)
                    pos_Y = self.correct_solution(Y)
                    target_Y = self.get_target(pos_Y)
                    Z = Y + self.generator.uniform(self.problem.lb, self.problem.ub) * LF_D
                    pos_Z = self.correct_solution(Z)
                    target_Z = self.get_target(pos_Z)
                    if self.compare_target(target_Y, self.pop[idx].target, self.problem.minmax):
                        agent = self.generate_empty_agent(pos_Y)
                        agent.target = target_Y
                        pop_new.append(agent)
                        continue
                    if self.compare_target(target_Z, self.pop[idx].target, self.problem.minmax):
                        agent = self.generate_empty_agent(pos_Z)
                        agent.target = target_Z
                        pop_new.append(agent)
                        continue
                    pop_new.append(self.pop[idx].copy())
        if self.mode not in self.AVAILABLE_MODES:
            for idx, agent in enumerate(pop_new):
                pop_new[idx].target = self.get_target(agent.solution)
        else:
            pop_new = self.update_target_for_population(pop_new)
        self.pop = self.greedy_selection_population(self.pop, pop_new, self.problem.minmax)
