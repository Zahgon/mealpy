#!/usr/bin/env python

import numpy as np


class ChaoticMap:

    @staticmethod
    def bernoulli_map(x: float, a: float = 0.5) -> float:
        pass

    @staticmethod
    def logistic_map(x: float, a: float = 4.0) -> float:
        pass

    @staticmethod
    def chebyshev_map(x: float, a: float = 4.0) -> float:
        pass

    @staticmethod
    def circle_map(x: float, a: float = 0.5, b: float = 0.2) -> float:
        pass

    @staticmethod
    def cubic_map(x: float, q: float = 2.59) -> float:
        pass

    @staticmethod
    def icmic_map(x: float, a: float = 0.7) -> float:
        pass

    @staticmethod
    def piecewise_map(x: float, a: float = 0.4) -> float:
        pass

    @staticmethod
    def singer_map(x: float, a: float = 1.07) -> float:
        pass

    @staticmethod
    def sinusoidal_map(x: float, a: float = 2.3) -> float:
        pass

    @staticmethod
    def tent_map(x: float) -> float:
        pass
