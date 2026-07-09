#!/usr/bin/env python

from typing import Union, List, Tuple
import numbers
import numpy as np


class Target:
    SUPPORTED_ARRAY = [tuple, list, np.ndarray]

    def __init__(self, objectives: Union[List, Tuple, np.ndarray, int, float] = None,
                 weights: Union[List, Tuple, np.ndarray] = None) -> None:
        """
        Initialize the Target with a list of objectives and a fitness value.

        Parameters:
            objectives: The list of objective values.
            weights: The weights for calculating fitness value
        """
        self._objectives, self._weights, self._fitness = None, None, None
        self.set_objectives(objectives)
        self.set_weights(weights)
        self.calculate_fitness(self.weights)

    def copy(self) -> 'Target':
        return Target(self.objectives, self.weights)

    @property
    def objectives(self):
        pass


    @property
    def weights(self):
        pass

    def set_weights(self, weights):
        if weights is None:
            self._weights = len(self.objectives)
        else:
            if type(weights) not in self.SUPPORTED_ARRAY:
                if isinstance(weights, numbers.Number):
                    weights = [weights, ] * len(self.objectives)
                else:
                    raise ValueError(f"Invalid weights. It should be a list, tuple, np.ndarray.")
            weights = np.array(weights).flatten()
        self._weights = weights

    @property
    def fitness(self):
        pass

    def calculate_fitness(self, weights: Union[List, Tuple, np.ndarray]) -> None:
        pass

    def __str__(self):
        return f"Objectives: {self.objectives}, Fitness: {self.fitness}"
