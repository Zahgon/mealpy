#!/usr/bin/env python

import numpy as np
from mealpy.optimizer import Optimizer


class DevSSA(Optimizer):
    def __init__(self, epoch: int = 10000, pop_size: int = 100, ST: float = 0.8, PD: float = 0.2, SD: float = 0.1, **kwargs: object) -> None:
        """
        Args:
            epoch (int): maximum number of iterations, default = 10000
            pop_size (int): number of population size, default = 100
            ST (float): ST in [0.5, 1.0], safety threshold value, default = 0.8
            PD (float): number of producers (percentage), default = 0.2
            SD (float): number of sparrows who perceive the danger, default = 0.1
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.ST = self.validator.check_float("ST", ST, (0, 1.0))
        self.PD = self.validator.check_float("PD", PD, (0, 1.0))
        self.SD = self.validator.check_float("SD", SD, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "ST", "PD", "SD"])
        self.n1 = int(self.PD * self.pop_size)
        self.n2 = int(self.SD * self.pop_size)
        self.sort_flag = True

    def amend_solution(self, solution: np.ndarray) -> np.ndarray:
        condition = np.logical_and(self.problem.lb <= solution, solution <= self.problem.ub)
        pos_rand = self.generator.uniform(self.problem.lb, self.problem.ub)
        return np.where(condition, solution, pos_rand)

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        r2 = self.generator.uniform()  # R2 in [0, 1], the alarm value, random value
        pop_new = []
        for idx in range(0, self.pop_size):
            if idx < self.n1:
                if r2 < self.ST:
                    des = epoch / (self.generator.uniform() * self.epoch + self.EPSILON)
                    if des > 5:
                        des = self.generator.normal()
                    x_new = self.pop[idx].solution * np.exp(des)
                else:
                    x_new = self.pop[idx].solution + self.generator.normal() * np.ones(self.problem.n_dims)
            else:
                _, (g_best, ), (g_worst, ) = self.get_special_agents(self.pop, n_best=1, n_worst=1, minmax=self.problem.minmax)
                if idx > int(self.pop_size / 2):
                    x_new = self.generator.normal() * np.exp((g_worst.solution - self.pop[idx].solution) / (idx + 1) ** 2)
                else:
                    x_new = g_best.solution + np.abs(self.pop[idx].solution - g_best.solution) * self.generator.normal()
            pos_new = self.correct_solution(x_new)
            agent = self.generate_empty_agent(pos_new)
            pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                agent.target = self.get_target(pos_new)
                self.pop[idx] = self.get_better_agent(self.pop[idx], agent, self.problem.minmax)
        if self.mode in self.AVAILABLE_MODES:
            pop_new = self.update_target_for_population(pop_new)
            self.pop = self.greedy_selection_population(self.pop, pop_new, self.problem.minmax)
        self.pop, best, worst = self.get_special_agents(self.pop, n_best=1, n_worst=1, minmax=self.problem.minmax)
        g_best, g_worst = best[0], worst[0]
        pop2 = [agent.copy() for agent in self.pop[self.n2:]]
        child = []
        for idx in range(0, len(pop2)):
            if self.compare_target(self.pop[idx].target, g_best.target, self.problem.minmax):
                x_new = pop2[idx].solution + self.generator.uniform(-1, 1) * (np.abs(pop2[idx].solution - g_worst.solution) /
                        (pop2[idx].target.fitness - g_worst.target.fitness + self.EPSILON))
            else:
                x_new = g_best.solution + self.generator.normal() * np.abs(pop2[idx].solution - g_best.solution)
            pos_new = self.correct_solution(x_new)
            agent = self.generate_empty_agent(pos_new)
            child.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                agent.target = self.get_target(pos_new)
                pop2[idx] = self.get_better_agent(pop2[idx], agent, self.problem.minmax)
        if self.mode in self.AVAILABLE_MODES:
            child = self.update_target_for_population(child)
            pop2 = self.greedy_selection_population(pop2, child, self.problem.minmax)
        self.pop = self.pop[:self.n2] + pop2


class OriginalSSA(DevSSA):
    def __init__(self, epoch: int = 10000, pop_size: int = 100, ST: float = 0.8, PD: float = 0.2, SD: float = 0.1, **kwargs: object) -> None:
        """
        Args:
            epoch (int): maximum number of iterations, default = 10000
            pop_size (int): number of population size, default = 100
            ST (float): ST in [0.5, 1.0], safety threshold value, default = 0.8
            PD (float): number of producers (percentage), default = 0.2
            SD (float): number of sparrows who perceive the danger, default = 0.1
        """
        super().__init__(epoch, pop_size, ST, PD, SD, **kwargs)

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        r2 = self.generator.uniform()  # R2 in [0, 1], the alarm value, random value
        pop_new = []
        for idx in range(0, self.pop_size):
            if idx < self.n1:
                if r2 < self.ST:
                    des = (idx + 1) / (self.generator.uniform() * self.epoch + self.EPSILON)
                    if des > 5:
                        des = self.generator.uniform()
                    x_new = self.pop[idx].solution * np.exp(des)
                else:
                    x_new = self.pop[idx].solution + self.generator.normal() * np.ones(self.problem.n_dims)
            else:
                _, x_p, worst = self.get_special_agents(self.pop, n_best=1, n_worst=1, minmax=self.problem.minmax)
                g_best, g_worst = x_p[0], worst[0]
                if idx > int(self.pop_size / 2):
                    x_new = self.generator.normal() * np.exp((g_worst.solution - self.pop[idx].solution) / (idx + 1) ** 2)
                else:
                    L = np.ones((1, self.problem.n_dims))
                    A = np.sign(self.generator.uniform(-1, 1, (1, self.problem.n_dims)))
                    A1 = A.T * np.linalg.inv(np.matmul(A, A.T)) * L
                    x_new = g_best.solution + np.matmul(np.abs(self.pop[idx].solution - g_best.solution), A1)
            pos_new = self.correct_solution(x_new)
            agent = self.generate_empty_agent(pos_new)
            pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                agent.target = self.get_target(pos_new)
                self.pop[idx] = self.get_better_agent(self.pop[idx], agent, self.problem.minmax)
        if self.mode in self.AVAILABLE_MODES:
            pop_new = self.update_target_for_population(pop_new)
            self.pop = self.greedy_selection_population(self.pop, pop_new, self.problem.minmax)
        self.pop, best, worst = self.get_special_agents(self.pop, n_best=1, n_worst=1, minmax=self.problem.minmax)
        g_best, g_worst = best[0], worst[0]
        pop2 = [agent.copy() for agent in self.pop[self.n2:]]
        child = []
        for idx in range(0, len(pop2)):
            if self.compare_target(self.pop[idx].target, g_best.target, self.problem.minmax):
                x_new = pop2[idx].solution + self.generator.uniform(-1, 1) * (np.abs(pop2[idx].solution - g_worst.solution) /
                    (pop2[idx].target.fitness - g_worst.target.fitness + self.EPSILON))
            else:
                x_new = g_best.solution + self.generator.normal() * np.abs(pop2[idx].solution - g_best.solution)
            pos_new = self.correct_solution(x_new)
            agent = self.generate_empty_agent(pos_new)
            child.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                agent.target = self.get_target(pos_new)
                pop2[idx] = self.get_better_agent(pop2[idx], agent, self.problem.minmax)
        if self.mode in self.AVAILABLE_MODES:
            child = self.update_target_for_population(child)
            pop2 = self.greedy_selection_population(pop2, child, self.problem.minmax)
        self.pop = self.pop[:self.n2] + pop2
