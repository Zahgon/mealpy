#!/usr/bin/env python

import numpy as np
from mealpy.optimizer import Optimizer


class DevEFO(Optimizer):

    def __init__(self, epoch: int = 10000, pop_size: int = 100, r_rate: float = 0.3,
                 ps_rate: float = 0.85, p_field: float = 0.1, n_field: float = 0.45, **kwargs: object) -> None:
        """
        Args:
            epoch (int): maximum number of iterations, default = 10000
            pop_size (int): number of population size, default = 100
            r_rate (float): default = 0.3     Like mutation parameter in GA but for one variable
            ps_rate (float): default = 0.85    Like crossover parameter in GA
            p_field (float): default = 0.1     portion of population, positive field
            n_field (float): default = 0.45    portion of population, negative field
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.r_rate = self.validator.check_float("r_rate", r_rate, (0, 1.0))
        self.ps_rate = self.validator.check_float("ps_rate", ps_rate, (0, 1.0))
        self.p_field = self.validator.check_float("p_field", p_field, (0, 1.0))
        self.n_field = self.validator.check_float("n_field", n_field, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "r_rate", "ps_rate", "p_field", "n_field"])
        self.phi = (1 + np.sqrt(5)) / 2  # golden ratio
        self.sort_flag = True

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        pop_new = []
        for idx in range(0, self.pop_size):
            r_idx1 = self.generator.integers(0, int(self.pop_size * self.p_field))  # top
            r_idx2 = self.generator.integers(int(self.pop_size * (1 - self.n_field)), self.pop_size)  # bottom
            r_idx3 = self.generator.integers(int((self.pop_size * self.p_field) + 1), int(self.pop_size * (1 - self.n_field)))  # middle
            if self.generator.random() < self.ps_rate:
                pos_new = self.pop[r_idx1].solution + self.phi * self.generator.random() * (self.g_best.solution - self.pop[r_idx3].solution) \
                          + self.generator.random() * (self.g_best.solution - self.pop[r_idx2].solution)
            else:
                pos_new = self.problem.generate_solution()
            if self.generator.random() < self.r_rate:
                RI = self.generator.integers(0, self.problem.n_dims)
                pos_new[self.generator.integers(0, self.problem.n_dims)] = self.generator.uniform(self.problem.lb[RI], self.problem.ub[RI])
            pos_new = self.correct_solution(pos_new)
            agent = self.generate_empty_agent(pos_new)
            pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                agent.target = self.get_target(pos_new)
                self.pop[idx] = self.get_better_agent(agent, self.pop[idx], self.problem.minmax)
        if self.mode in self.AVAILABLE_MODES:
            pop_new = self.update_target_for_population(pop_new)
            self.pop = self.greedy_selection_population(self.pop, pop_new, self.problem.minmax)


class OriginalEFO(DevEFO):

    def __init__(self, epoch: int = 10000, pop_size: int = 100, r_rate: float = 0.3,
                 ps_rate: float = 0.85, p_field: float = 0.1, n_field: float = 0.45, **kwargs: object) -> None:
        """
        Args:
            epoch (int): maximum number of iterations, default = 10000
            pop_size (int): number of population size, default = 100
            r_rate (float): default = 0.3     Like mutation parameter in GA but for one variable
            ps_rate (float): default = 0.85    Like crossover parameter in GA
            p_field (float): default = 0.1     portion of population, positive field
            n_field (float): default = 0.45    portion of population, negative field
        """
        super().__init__(epoch, pop_size, r_rate, ps_rate, p_field, n_field, **kwargs)
        self.support_parallel_modes = False

    def amend_solution(self, solution: np.ndarray) -> np.ndarray:
        rd = self.generator.uniform(self.problem.lb, self.problem.ub)
        condition = np.logical_and(self.problem.lb <= solution, solution <= self.problem.ub)
        return np.where(condition, solution, rd)

    def initialization(self):
        if self.pop is None:
            self.pop = self.generate_population(self.pop_size)
        self.r_index1 = self.generator.integers(0, int(self.pop_size * self.p_field), (self.problem.n_dims, self.epoch))
        self.r_index2 = self.generator.integers(int(self.pop_size * (1 - self.n_field)), self.pop_size, (self.problem.n_dims, self.epoch))
        self.r_index3 = self.generator.integers(int((self.pop_size * self.p_field) + 1), int(self.pop_size * (1 - self.n_field)), (self.problem.n_dims, self.epoch))
        self.ps = self.generator.uniform(0, 1, (self.problem.n_dims, self.epoch))
        self.r_force = self.generator.uniform(0, 1, self.epoch)
        self.rp = self.generator.uniform(0, 1, self.epoch)
        self.randomization = self.generator.uniform(0, 1, self.epoch)
        self.RI = 0

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        iter01 = epoch-1
        r = self.r_force[iter01]
        x_new = np.zeros(self.problem.n_dims)  # temporary array to store generated particle
        for idx in range(0, self.problem.n_dims):
            if self.ps[idx, iter01] > self.ps_rate:
                x_new[idx] = self.pop[self.r_index3[idx, iter01]].solution[idx] + \
                           self.phi * r * (self.pop[self.r_index1[idx, iter01]].solution[idx] - self.pop[self.r_index3[idx, iter01]].solution[idx]) + \
                           r * (self.pop[self.r_index3[idx, iter01]].solution[idx] - self.pop[self.r_index2[idx, iter01]].solution[idx])
            else:
                x_new[idx] = self.pop[self.r_index1[idx, iter01]].solution[idx]
        if self.rp[iter01] < self.r_rate:
            x_new[self.RI] = self.problem.lb[self.RI] + (self.problem.ub[self.RI] - self.problem.lb[self.RI]) * self.randomization[iter01]
            RI = self.RI + 1
            if RI >= self.problem.n_dims:
                self.RI = 0
        pos_new = self.correct_solution(x_new)
        agent = self.generate_agent(pos_new)
        self.pop[-1] = agent
