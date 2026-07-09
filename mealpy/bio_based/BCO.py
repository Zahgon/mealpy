#!/usr/bin/env python

import numpy as np
from mealpy.optimizer import Optimizer


class OriginalBCO(Optimizer):

    def __init__(self, epoch: int = 10000, pop_size: int = 100, c_min: float = 0.01, c_max: float = 0.2,
                 n_chemotaxis: int = 1, max_swim_steps: int = 4, energy_threshold: float = 0.5,
                 migration_prob: float = 0.1, **kwargs: object) -> None:
        """
        Initialize the algorithm components.

        Args:
            epoch: Maximum number of iterations, default = 10000
            pop_size: Number of population size, default = 100
            c_min: Minimum chemotaxis step size
            c_max: Maximum chemotaxis step size
            n_chemotaxis: Nonlinear parameter for chemotaxis step
            max_swim_steps: Maximum swimming steps
            energy_threshold: Energy threshold for reproduction/elimination
            migration_prob: Migration probability
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.c_min = self.validator.check_float("c_min", c_min, (0., 1.0))
        self.c_max = self.validator.check_int("c_max", c_max, (c_min, 10.0))
        self.n_chemotaxis = self.validator.check_int("n_chemotaxis", n_chemotaxis, (1, 5))
        self.max_swim_steps = self.validator.check_int("max_swim_steps", max_swim_steps, (2, 10))
        self.energy_threshold = self.validator.check_float("energy_threshold", energy_threshold, (0, 1.0))
        self.migration_prob = self.validator.check_float("migration_prob", migration_prob, (0, 1.0))
        self.set_parameters(["epoch", "pop_size", "c_min", "c_max", "n_chemotaxis", "max_swim_steps", "energy_threshold", "migration_prob"])
        self.sort_flag = False

    def initialize_variables(self):
        self.energy = self.generator.uniform(0, 1, self.pop_size)

    def initialization(self) -> None:
        if self.pop is None:
            self.pop = self.generate_population(self.pop_size)
        self.pop_local = self.pop.copy()

    def get_energy(self, best, worst, fits):
        if best.target.fitness == worst.target.fitness:
            norm_fit = np.zeros(self.pop_size)
        else:
            norm_fit = (fits - worst.target.fitness) / (best.target.fitness - worst.target.fitness)
        return 1 - norm_fit

    def evolve(self, epoch: int) -> None:
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch: The current iteration
        """
        _, best, worst = self.get_special_agents(self.pop, n_best=1, n_worst=1, minmax=self.problem.minmax)
        fits = np.array([agent.target.fitness for agent in self.pop])
        energy = self.get_energy(best[0], worst[0], fits)

        step = self.c_min + (self.c_max - self.c_min) * (1 - epoch / self.epoch) ** self.n_chemotaxis
        pop = []
        for idx in range(0, self.pop_size):

            f_i = self.generator.random()
            personal_direction = self.pop_local[idx].solution - self.pop[idx].solution
            global_direction = self.g_best.solution - self.pop[idx].solution

            turbulent = self.generator.normal(0, 0.1, self.problem.n_dims)
            pos_new = f_i * global_direction + (1 - f_i) * personal_direction + turbulent
            for jdx in range(0, self.max_swim_steps):
                pos_new = f_i * global_direction + (1 - f_i) * personal_direction
            pos_new = self.pop[idx].solution + step * pos_new
            pos_new = self.correct_solution(pos_new)
            agent_new = self.generate_empty_agent(pos_new)
            pop.append(agent_new)
            if self.mode not in self.AVAILABLE_MODES:
                agent_new.target = self.get_target(pos_new)
                self.pop[idx] = self.get_better_agent(self.pop[idx], agent_new, minmax=self.problem.minmax)
        if self.mode in self.AVAILABLE_MODES:
            pop = self.update_target_for_population(pop)
            self.pop = self.greedy_selection_population(self.pop, pop, self.problem.minmax)

        for idx in range(0, self.pop_size):
            exchange_type = self.generator.choice(['individual', 'group'])
            if exchange_type == 'individual':
                if self.generator.random() < 0.5:
                    if idx == 0:
                        neighbor = 1
                    elif idx == self.pop_size - 1:
                        neighbor = self.pop_size - 2
                    else:
                        neighbor = idx + 1 if self.generator.random() < 0.5 else idx - 1
                else:
                    neighbor = self.generator.choice(list(set(range(self.pop_size)) - {idx}))

                if self.compare_target(self.pop[neighbor].target, self.pop[idx].target):
                    self.pop[idx] = self.pop[neighbor]
            else:
                if self.compare_target(self.pop[idx].target, self.g_best.target):
                    self.pop[idx].solution += 0.1 * (self.g_best.solution - self.pop[idx].solution)
        self.pop = self.update_target_for_population(self.pop)

        for idx in range(0, self.pop_size):
            sorted_indices = np.argsort(self.energy)[::-1]  # Descending order

            n_reproduce = self.pop_size // 2
            reproduction_candidates = sorted_indices[:n_reproduce]

            n_eliminate = self.pop_size // 4
            elimination_candidates = sorted_indices[-n_eliminate:]

            for i in range(min(n_eliminate, n_reproduce)):
                parent_idx = reproduction_candidates[i % n_reproduce]
                child_idx = elimination_candidates[i]

                mutation = np.random.normal(0, 0.1, self.dim)
                self.positions[child_idx] = self.positions[parent_idx] + mutation

                self.positions[child_idx] = np.clip(self.positions[child_idx],
                                                    self.bounds[0], self.bounds[1])

            def migration(self):
                pass

            pos_new = self.pop[idx].solution.copy()
            for j in range(self.problem.n_dims):
                if self.generator.random() < self.mr[idx]:  # Should we immigrate?
                    random_number = self.generator.random() * np.sum(self.mu)
                    select = self.mu[0]
                    select_index = 0
                    while (random_number > select) and (select_index < self.pop_size - 1):
                        select_index += 1
                        select += self.mu[select_index]
                    pos_new[j] = self.pop[select_index].solution[j]
            noise = self.generator.uniform(self.problem.lb, self.problem.ub)
            condition = self.generator.random(self.problem.n_dims) < self.p_m
            pos_new = np.where(condition, noise, pos_new)
            pos_new = self.correct_solution(pos_new)
            agent_new = self.generate_empty_agent(pos_new)
            pop.append(agent_new)
            if self.mode not in self.AVAILABLE_MODES:
                agent_new.target = self.get_target(pos_new)
                self.pop[idx] = self.get_better_agent(self.pop[idx], agent_new, minmax=self.problem.minmax)
        if self.mode in self.AVAILABLE_MODES:
            pop = self.update_target_for_population(pop)
            self.pop = self.greedy_selection_population(self.pop, pop, self.problem.minmax)
        self.pop = self.get_sorted_and_trimmed_population(self.pop + pop_elites, self.pop_size, self.problem.minmax)
