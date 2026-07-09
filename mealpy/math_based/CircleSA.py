#!/usr/bin/env python

import numpy as np
from mealpy.optimizer import Optimizer


class OriginalCircleSA(Optimizer):

    def __init__(self, epoch=10000, pop_size=100, c_factor=0.8, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.c_factor = self.validator.check_float("c_factor", c_factor, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "c_factor"])
        self.sort_flag = False

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        a = np.pi - np.pi * (epoch/self.epoch)**2       # Eq. 8
        p = 1 - 0.9 * (epoch / self.epoch) ** 0.5
        threshold = self.c_factor * self.epoch
        pop_new = []
        for idx in range(0, self.pop_size):
            w = a * self.generator.random() - a
            if epoch > threshold:
                x_new = self.g_best.solution + (self.g_best.solution - self.pop[idx].solution) * np.tan(w * self.generator.random())
            else:
                x_new = self.g_best.solution - (self.g_best.solution - self.pop[idx].solution) * np.tan(w * p)
            pos_new = self.correct_solution(x_new)
            agent = self.generate_empty_agent(pos_new)
            pop_new.append(agent)
            if self.mode not in self.AVAILABLE_MODES:
                pop_new[-1].target = self.get_target(pos_new)
        self.pop = self.update_target_for_population(pop_new)
