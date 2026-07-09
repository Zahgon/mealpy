#!/usr/bin/env python

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.agent import Agent


class OriginalArchOA(Optimizer):

    def __init__(self, epoch: int = 10000, pop_size: int = 100, c1: float = 2, c2: float = 6,
                 c3: float = 2, c4: float = 0.5, acc_max: float = 0.9, acc_min: float = 0.1, **kwargs: object) -> None:
        """
        Args:
            epoch (int): maximum number of iterations, default = 10000
            pop_size (int): number of population size, default = 100
            c1 (float): factor, default belongs [1, 2]
            c2 (float): factor, Default belongs [2, 4, 6]
            c3 (float): factor, Default belongs [1, 2]
            c4 (float): factor, Default belongs [0.5, 1]
            acc_max (float): acceleration max, Default 0.9
            acc_min (float): acceleration min, Default 0.1
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.c1 = self.validator.check_float("c1", c1, [1, 3])
        self.c2 = self.validator.check_float("c2", c2, [2, 6])
        self.c3 = self.validator.check_float("c3", c3, [1, 3])
        self.c4 = self.validator.check_float("c4", c4, (0, 1.0))
        self.acc_max = self.validator.check_float("acc_max", acc_max, (0.3, 1.0))
        self.acc_min = self.validator.check_float("acc_min", acc_min, (0, 0.3))
        self.set_parameters(["epoch", "pop_size", "c1", "c2", "c3", "c4", "acc_max", "acc_min"])
        self.sort_flag = False

    def generate_empty_agent(self, solution: np.ndarray = None) -> Agent:
        if solution is None:
            solution = self.problem.generate_solution(encoded=True)
        den = self.generator.uniform(self.problem.lb, self.problem.ub)          # Density
        vol = self.generator.uniform(self.problem.lb, self.problem.ub)          # Volume
        acc = self.problem.lb + self.generator.uniform(self.problem.lb, self.problem.ub) * (self.problem.ub - self.problem.lb)  # Acceleration
        return Agent(solution=solution, den=den, vol=vol, acc=acc)

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        tf = np.exp(epoch / self.epoch)
        ddf = np.exp(1. - epoch / self.epoch) - epoch / self.epoch
        list_acc = []
        for idx in range(0, self.pop_size):
            new_den = self.pop[idx].den + self.generator.uniform() * (self.g_best.den - self.pop[idx].den)
            new_vol = self.pop[idx].vol + self.generator.uniform() * (self.g_best.vol - self.pop[idx].vol)
            if tf <= 0.5:
                id_rand = self.generator.choice(list(set(range(0, self.pop_size)) - {idx}))
                new_acc = (self.pop[id_rand].den + self.pop[id_rand].vol * self.pop[id_rand].acc) / (new_den * new_vol)
            else:
                new_acc = (self.g_best.den + self.g_best.vol * self.g_best.acc) / (new_den * new_vol)
            list_acc.append(new_acc)
            self.pop[idx].den = new_den
            self.pop[idx].vol = new_vol
        min_acc = np.min(list_acc)
        max_acc = np.max(list_acc)
        for idx in range(0, self.pop_size):
            self.pop[idx].acc = self.acc_max * (list_acc[idx] - min_acc) / (max_acc - min_acc + self.EPSILON) + self.acc_min
        pop_new = []
        for idx in range(0, self.pop_size):
            agent = self.pop[idx].copy()
            if tf <= 0.5:  # update position using Eq. 13
                id_rand = self.generator.choice(list(set(range(0, self.pop_size)) - {idx}))
                pos_new = self.pop[idx].solution + self.c1 * self.generator.uniform() * \
                          self.pop[idx].acc * ddf * (self.pop[id_rand].solution - self.pop[idx].solution)
            else:
                p = 2 * self.generator.random() - self.c4
                f = 1 if p <= 0.5 else -1
                t = self.c3 * tf
                pos_new = self.g_best.solution + f * self.c2 * self.generator.random() * self.pop[idx].acc * \
                          ddf * (t * self.g_best.solution - self.pop[idx].solution)
            agent.solution = self.correct_solution(pos_new)
            pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                agent.target = self.get_target(pos_new)
                self.pop[idx] = self.get_better_agent(agent, self.pop[idx], self.problem.minmax)
        if self.mode in self.AVAILABLE_MODES:
            pop_new = self.update_target_for_population(pop_new)
            self.pop = self.greedy_selection_population(self.pop, pop_new, self.problem.minmax)
