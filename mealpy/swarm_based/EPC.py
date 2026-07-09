#!/usr/bin/env python

import numpy as np
from mealpy.optimizer import Optimizer


class DevEPC(Optimizer):

    def __init__(self, epoch=10000, pop_size=100, heat_damping_factor: float = 0.95,
                 mutation_factor: float = 0.5, spiral_a: float = 1.0, spiral_b: float = 0.5, **kwargs):
        """
        Args:
            epoch (int): maximum number of iterations, default = 10000
            pop_size (int): number of population size, default = 100
            heat_damping_factor (float): Damping factor for heat radiation, default = 0.95
            mutation_factor (float): Mutation factor for random movement, default = 0.1
            spiral_a (float): Constant for logarithmic spiral movement, default = 1.0
            spiral_b (float): Constant for logarithmic spiral movement, default = 0.5
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.heat_damping_factor = self.validator.check_float("heat_damping_factor", heat_damping_factor, [0.0, 1.0])
        self.mutation_factor = self.validator.check_float("mutation_factor", mutation_factor, [0.0, 1.0])
        self.spiral_a = self.validator.check_float("spiral_a", spiral_a, [0.0, 100.0])
        self.spiral_b = self.validator.check_float("spiral_b", spiral_b, [0.0, 100.0])
        self.set_parameters(["epoch", "pop_size", "heat_damping_factor", "mutation_factor", "spiral_a", "spiral_b"])
        self.sort_flag = False
        self.is_parallelizable = False

    def initialize_variables(self):
        self.surface_area = 0.56  # m^2 (total surface area of emperor penguin)
        self.emissivity = 0.98  # emissivity of bird plumage
        self.stefan_boltzmann = 5.6703e-8  # W/m^2K^4
        self.body_temperature = 308.15  # K (35°C)
        self.mu = 0.01  # Attenuation coefficient (can be tuned)
        self.heat_radiation = (self.surface_area * self.emissivity * self.stefan_boltzmann * (self.body_temperature ** 4))

    def calculate_attractiveness(self, heat_radiation: float, distance: float) -> float:
        """
        Calculate attractiveness between two penguins based on heat radiation and distance

        Parameters:
        -----------
        heat_radiation : float
            Heat radiation of the source penguin
        distance : float
            Distance between penguins

        Returns:
        --------
        float : Attractiveness value
        """
        if distance == 0:
            return heat_radiation
        else:
            return heat_radiation * np.exp(-self.mu * distance) / distance

    def spiral_movement(self, penguin_i: np.ndarray, penguin_j: np.ndarray, attractiveness: float) -> np.ndarray:
        """
        Calculate spiral-like movement from penguin i towards penguin j

        Parameters:
        -----------
        penguin_i : np.ndarray
            Position of penguin i (moving penguin)
        penguin_j : np.ndarray
            Position of penguin j (target penguin)
        attractiveness : float
            Attractiveness value between penguins

        Returns:
        --------
        np.ndarray : New position after spiral movement
        """
        diff = penguin_j - penguin_i
        distance = np.linalg.norm(diff)
        if distance == 0 or np.allclose(penguin_i, penguin_j):
            return penguin_i.copy()
        direction = diff / distance
        move_distance = attractiveness * distance * self.spiral_a
        theta = self.spiral_b * np.pi
        rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)],
                                    [np.sin(theta), np.cos(theta)]])
        if self.problem.n_dims >= 2:
            rotated_dir = direction.copy()
            rotated_dir[:2] = rotation_matrix @ direction[:2]
        else:
            rotated_dir = direction
        new_position = (penguin_i + move_distance * rotated_dir +
                        self.current_mutation_factor * self.generator.uniform(-1, 1, self.problem.n_dims))
        return new_position

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        self.heat_radiation = self.heat_radiation * self.heat_damping_factor
        self.current_mutation_factor = self.mutation_factor * (1 - epoch / self.epoch)

        for idx in range(self.pop_size):
            for jdx in range(self.pop_size):
                if self.compare_target(self.pop[jdx].target, self.pop[idx].target, self.problem.minmax):
                    distance = np.linalg.norm(self.pop[jdx].solution - self.pop[idx].solution)
                    attractiveness = self.calculate_attractiveness(self.heat_radiation, distance)
                    if attractiveness > 1:
                        attractiveness = 1.0 / (1.0 + attractiveness)
                    pos_new = self.spiral_movement(self.pop[idx].solution, self.pop[jdx].solution, attractiveness)
                    pos_new = self.correct_solution(pos_new)
                    agent = self.generate_agent(pos_new)
                    if self.compare_target(agent.target, self.pop[idx].target, self.problem.minmax):
                        self.pop[idx] = agent
