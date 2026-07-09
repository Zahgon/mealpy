#!/usr/bin/env python

import numpy as np
from mealpy.optimizer import Optimizer


class OriginalESO(Optimizer):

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
        self.is_parallelizable = False

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        pos_pop = np.array([agent.solution for agent in self.pop])
        mean_pos = np.mean(pos_pop, axis=0)
        std_pos = np.sqrt(np.mean(np.sum((pos_pop - mean_pos)**2, axis=1)))
        peak_to_peak = np.max(np.max(pos_pop, axis=0) - np.min(pos_pop, axis=0))
        if peak_to_peak <= 0:
            resistance = 0
            ionized_pop = []
        else:
            resistance = std_pos / peak_to_peak
            percentile_threshold = (resistance / 2) * 100
            fits = np.array([agent.target.fitness for agent in self.pop])
            fitness_percentile = np.percentile(fits, percentile_threshold)
            ionized_indices = np.where(fits <= fitness_percentile)[0]
            ionized_pop = [self.pop[idx] for idx in ionized_indices]

        if resistance <= 0:
            fc = 1.0
        else:
            try:
                exp_term = np.exp(resistance) / resistance
                log_term = np.log(1. - resistance) if resistance < 1 else 0
                beta = 1. / (1. + np.exp(-exp_term) * (resistance - abs(log_term)))
            except (OverflowError, ValueError):
                beta = 0.5
            try:
                fc = (np.exp(resistance) + np.exp(1 - resistance) * abs(np.log(resistance)) * beta)
            except (OverflowError, ValueError):
                fc = 1.0

        if resistance <= 0:
            fi = fc
        else:
            try:
                exp_term = np.exp(resistance) / resistance
                iter_ratio = epoch / self.epoch
                log_term = np.log(1 - iter_ratio) if iter_ratio < 1 else 0
                gama = 1 / (1 + np.exp(-exp_term * (resistance - abs(log_term))))
            except (OverflowError, ValueError):
                gama = 0.5
            fi = fc * gama

        if fc > 0:
            storm_power = (resistance * fi) / fc
        else:
            storm_power = 0

        pop_new = []
        for idx in range(0, self.pop_size):
            if idx == 0 or len(ionized_pop) == 0:
                agent = self.generate_empty_agent()
            else:
                alpha = ionized_pop[self.generator.integers(0, len(ionized_pop))]
                perturbation = self.generator.normal(loc=0, scale=storm_power, size=self.problem.n_dims)
                pos_new = alpha.solution + perturbation
                pos_new = self.correct_solution(pos_new)
                agent = self.generate_agent(pos_new)
            agent.target = self.get_target(agent.solution)

            in_ionized = False
            for alpha in ionized_pop:
                if np.linalg.norm(agent.solution - alpha.solution) < 0.1:
                    in_ionized = True
                    break

            if in_ionized:
                pos_new = agent.solution * storm_power
            else:
                if len(ionized_pop) > 0:
                    avg_ionized = np.mean([agent.solution for agent in ionized_pop], axis=0)
                    pos_new = avg_ionized + storm_power * np.exp(fc) * self.generator.uniform(-fc, fc, self.problem.n_dims)
                else:
                    pos_new = self.generator.uniform(self.problem.lb, self.problem.ub, self.problem.n_dims)
            pos_new = self.correct_solution(pos_new)
            agent_new = self.generate_agent(pos_new)

            if self.compare_target(agent_new.target, agent.target):
                pop_new.append(agent_new)
            else:
                pop_new.append(agent)
        self.pop = pop_new
