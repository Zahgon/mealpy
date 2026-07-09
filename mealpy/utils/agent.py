#!/usr/bin/env python

from typing import Any
import numpy as np
from mealpy.utils.target import Target


class Agent:
    ID = 0

    def __init__(self, solution: np.ndarray = None, target: Target = None, **kwargs) -> None:
        self.solution = solution
        self.target = target
        self.set_kwargs(kwargs)
        self.kwargs = kwargs
        self.id = self.increase()


    def __getattr__(self, name: str) -> Any:
        return self.__dict__.get(name, None)


    def copy(self) -> 'Agent':
        agent = Agent(self.solution, self.target.copy(), **self.kwargs)
        for attr, value in vars(self).items():
            if attr not in ['target', 'solution', 'id', 'kwargs']:
                setattr(agent, attr, value)
        return agent


    def update(self, **kwargs) -> None:
        for attr, value in kwargs.items():
            setattr(self, attr, value)

    def sync_if_duplicate(self, other: "Agent") -> bool:
        pass

    def _compare_fitness(self, other: "Agent", minmax: str = "min") -> int:
        pass

    def get_better_solution(self, other: "Agent", minmax: str = "min") -> "Agent":
        pass

    def is_better_than(self, other: "Agent", minmax: str = "min") -> bool:
        pass

    def __repr__(self):     # represent
        return f"id: {self.id}, target: {self.target}, solution: {self.solution}"

    def __eq__(self, other):
        """ Check if two agents are equal based on their solutions with a tolerance."""
        if not isinstance(other, Agent):
            return False
        return np.allclose(self.solution, other.solution, atol=1e-6)

    def __hash__(self):
        """ Generate a hash based on the solution of the agent.
            This is useful for using agents in sets or as dictionary keys."""
        return hash(tuple(np.round(self.solution, 6)))
