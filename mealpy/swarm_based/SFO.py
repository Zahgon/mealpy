#!/usr/bin/env python

import numpy as np
from mealpy.optimizer import Optimizer


class OriginalSFO(Optimizer):

    def __init__(self, epoch: int = 10000, pop_size: int = 100, pp: float = 0.1, AP: float = 4.0, epsilon: float = 0.0001, **kwargs: object) -> None:
        """
        Args:
            epoch (int): maximum number of iterations, default = 10000
            pop_size (int): number of population size, default = 100, SailFish pop size
            pp (float): the rate between SailFish and Sardines (N_sf = N_s * pp) = 0.25, 0.2, 0.1
            AP (float): coefficient for decreasing the value of Power Attack linearly from AP to 0
            epsilon (float): should be 0.0001, 0.001
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.pp = self.validator.check_float("pp", pp, (0, 1.0))
        self.AP = self.validator.check_float("AP", AP, (0, 100))
        self.epsilon = self.validator.check_float("epsilon", epsilon, (0, 0.1))
        self.set_parameters(["epoch", "pop_size", "pp", "AP", "epsilon"])
        self.sort_flag = True
        self.s_size = int(self.pop_size / self.pp)

    def initialization(self):
        if self.pop is None:
            self.pop = self.generate_population(self.pop_size)      # pop = sailfish
        self.s_pop = self.generate_population(self.s_size)
        self.s_gbest = self.get_best_agent(self.s_pop, self.problem.minmax)          # s_pop = sardines

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        pop_new = []
        PD = 1 - self.pop_size / (self.pop_size + self.s_size)
        for idx in range(0, self.pop_size):
            lamda_i = 2 * self.generator.uniform() * PD - PD
            pos_new = self.s_gbest.solution - lamda_i * \
                (self.generator.uniform() * (self.pop[idx].solution + self.s_gbest.solution) / 2 - self.pop[idx].solution)
            pos_new = self.correct_solution(pos_new)
            agent = self.generate_empty_agent(pos_new)
            pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                agent.target = self.get_target(pos_new)
                self.pop[idx] = self.get_better_agent(self.pop[idx], agent, self.problem.minmax)
        if self.mode in self.AVAILABLE_MODES:
            pop_new = self.update_target_for_population(pop_new)
            self.pop = self.greedy_selection_population(self.pop, pop_new, self.problem.minmax)
        AP = self.AP * (1. - 2. * epoch * self.epsilon)
        if AP < 0.5:
            alpha = int(self.s_size * np.abs(AP))
            beta = int(self.problem.n_dims * np.abs(AP))
            list1 = self.generator.choice(range(0, self.s_size), alpha)
            for idx in range(0, self.s_size):
                if idx in list1:
                    pos_new = self.s_pop[idx].solution.copy()
                    list2 = self.generator.choice(range(0, self.problem.n_dims), beta, replace=False)
                    pos_new[list2] = (self.generator.uniform(0, 1, self.problem.n_dims) * (self.s_gbest.solution - self.s_pop[idx].solution + AP))[list2]
                    pos_new = self.correct_solution(pos_new)
                    agent = self.generate_empty_agent(pos_new)
                    if self.mode not in self.AVAILABLE_MODES:
                        agent.target = self.get_target(pos_new)
                        self.s_pop[idx] = agent
        else:
            for idx in range(0, self.s_size):
                pos_new = self.generator.uniform() * (self.g_best.solution - self.s_pop[idx].solution + AP)
                pos_new = self.correct_solution(pos_new)
                agent = self.generate_empty_agent(pos_new)
                if self.mode not in self.AVAILABLE_MODES:
                    agent.target = self.get_target(pos_new)
                    self.s_pop[idx] = agent
        self.s_pop = self.update_target_for_population(self.s_pop)
        self.pop = self.get_sorted_and_trimmed_population(self.pop, self.pop_size, self.problem.minmax)
        self.s_pop = self.get_sorted_and_trimmed_population(self.s_pop, len(self.s_pop), self.problem.minmax)
        for idx in range(0, self.pop_size):
            for jdx in range(0, self.s_size):
                if self.compare_target(self.s_pop[jdx].target, self.pop[idx].target, self.problem.minmax):
                    self.pop[idx] = self.s_pop[jdx].copy()
                    del self.s_pop[jdx]
                break  #### This simple keyword helped reducing ton of comparing operation.
        temp = self.s_size - len(self.s_pop)
        if temp == 1:
            self.s_pop = self.s_pop + [self.generate_agent()]
        else:
            self.s_pop = self.s_pop + self.generate_population(self.s_size - len(self.s_pop))
        self.s_gbest = self.get_best_agent(self.s_pop, self.problem.minmax)


class ImprovedSFO(Optimizer):
    def __init__(self, epoch: int = 10000, pop_size: int = 100, pp: float = 0.1, **kwargs: object) -> None:
        """
        Args:
            epoch (int): maximum number of iterations, default = 10000
            pop_size (int): number of population size, default = 100, SailFish pop size
            pp (float): the rate between SailFish and Sardines (N_sf = N_s * pp) = 0.25, 0.2, 0.1
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.pp = self.validator.check_float("pp", pp, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "pp"])
        self.sort_flag = True
        self.s_size = int(self.pop_size / self.pp)

    def initialization(self):
        if self.pop is None:
            self.pop = self.generate_population(self.pop_size)
        self.s_pop = self.generate_population(self.s_size)
        self.s_gbest = self.get_best_agent(self.s_pop, self.problem.minmax)

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        pop_new = []
        for idx in range(0, self.pop_size):
            PD = 1 - len(self.pop) / (len(self.pop) + len(self.s_pop))
            lamda_i = 2 * self.generator.uniform() * PD - PD
            pos_new = self.s_gbest.solution - \
                lamda_i * (self.generator.uniform() * (self.g_best.solution + self.s_gbest.solution) / 2 - self.pop[idx].solution)
            pos_new = self.correct_solution(pos_new)
            agent = self.generate_empty_agent(pos_new)
            pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                agent.target = self.get_target(pos_new)
                self.pop[idx] = self.get_better_agent(self.pop[idx], agent, self.problem.minmax)
        if self.mode in self.AVAILABLE_MODES:
            pop_new = self.update_target_for_population(pop_new)
            self.pop = self.greedy_selection_population(self.pop, pop_new, self.problem.minmax)
        AP = 1 - epoch * 1.0 / self.epoch
        if AP < 0.5:
            for idx in range(0, len(self.s_pop)):
                temp = (self.g_best.solution + AP) / 2
                pos_new = self.problem.lb + self.problem.ub - temp + self.generator.uniform() * (temp - self.s_pop[idx].solution)
                pos_new = self.correct_solution(pos_new)
                agent = self.generate_empty_agent(pos_new)
                if self.mode not in self.AVAILABLE_MODES:
                    agent.target = self.get_target(pos_new)
                    self.s_pop[idx] = agent
        else:
            for idx in range(0, len(self.s_pop)):
                pos_new = self.generator.uniform() * (self.g_best.solution - self.s_pop[idx].solution + AP)
                pos_new = self.correct_solution(pos_new)
                agent = self.generate_empty_agent(pos_new)
                if self.mode not in self.AVAILABLE_MODES:
                    agent.target = self.get_target(pos_new)
                    self.s_pop[idx] = agent
        self.s_pop = self.update_target_for_population(self.s_pop)
        self.pop = self.get_sorted_and_trimmed_population(self.pop, self.pop_size, self.problem.minmax)
        self.s_pop = self.get_sorted_and_trimmed_population(self.s_pop, len(self.s_pop), self.problem.minmax)
        for idx in range(0, self.pop_size):
            for jdx in range(0, len(self.s_pop)):
                if self.compare_target(self.s_pop[jdx].target, self.pop[idx].target, self.problem.minmax):
                    self.pop[idx] = self.s_pop[jdx].copy()
                    del self.s_pop[jdx]
                break  #### This simple keyword helped reducing ton of comparing operation.
        self.s_pop = self.s_pop + self.generate_population(self.s_size - len(self.s_pop))
        self.s_gbest = self.get_best_agent(self.s_pop, self.problem.minmax)
