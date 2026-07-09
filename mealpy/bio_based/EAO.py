#!/usr/bin/env python

import numpy as np
from mealpy.optimizer import Optimizer


class OriginalEAO(Optimizer):

    def __init__(self, epoch: int = 10000, pop_size: int = 100, ec: float = 0.1, **kwargs: object) -> None:
        """
        Initialize the algorithm components.

        Args:
            epoch: Maximum number of iterations, default = 10000
            pop_size: Number of population size, default = 100
            ec: Enzyme Concentration, default=0.1
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.ec = self.validator.check_float("ec", ec, [0., 100])
        self.set_parameters(["epoch", "pop_size", "ec"])
        self.sort_flag = False
        self.is_parallelizable = False

    def evolve(self, epoch: int) -> None:
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch: The current iteration
        """
        AF = np.sqrt(epoch/ self.epoch)

        for idx in range(self.pop_size):
            r1 = self.generator.random(size=self.problem.n_dims)
            pos1 = (self.g_best.solution - self.pop[idx].solution) + r1 * np.sin(AF * self.pop[idx].solution)
            pos1 = self.correct_solution(pos1)
            agent1 = self.generate_agent(pos1)

            j1, j2 = self.generator.choice(list(set(range(0, self.pop_size)) - {idx}), size=2, replace=False)

            scA1 = self.ec + (1 - self.ec) * self.generator.random(size=self.problem.n_dims)
            exA = AF * (self.ec + (1 - self.ec) * self.generator.random(size=self.problem.n_dims))
            posA = self.pop[idx].solution + scA1 * (self.pop[j1].solution - self.pop[j2].solution) + exA * (self.g_best.solution - self.pop[idx].solution)
            posA = self.correct_solution(posA)
            agentA = self.generate_agent(posA)

            scB1 = self.ec + (1 - self.ec) * self.generator.random()
            exB = AF * (self.ec + (1 - self.ec) * self.generator.random())
            posB = self.pop[idx].solution + scB1 * (self.pop[j1].solution - self.pop[j2].solution) + exB * (self.g_best.solution - self.pop[idx].solution)
            posB = self.correct_solution(posB)
            agentB = self.generate_agent(posB)

            pop_new = [self.pop[idx], agent1, agentA, agentB]
            self.pop[idx] = self.get_best_agent(pop_new, minmax=self.problem.minmax)
