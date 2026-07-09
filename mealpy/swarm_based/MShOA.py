#!/usr/bin/env python


import numpy as np
from mealpy.optimizer import Optimizer


class OriginalMShOA(Optimizer):

    def __init__(self, epoch: int = 10000, pop_size: int = 100, polarization_rate: float = 0.5,
                 strike_factor: float = 1.5, k_value: float = 0.3, **kwargs: object) -> None:
        """
        Args:
            epoch: maximum number of iterations, default = 10000
            pop_size: number of population size, default = 100
            polarization_rate: [DEPRECATED - kept for backward compatibility] 
                              PTI mechanism now handles strategy selection automatically
            strike_factor: [DEPRECATED] Not used in original equation (Equation 14 uses circular motion)
            k_value: Upper bound for k parameter in defense/shelter phase (Strategy 3, Equation 15). 
                    k is sampled from U(0, k_value). Default = 0.3 (matches paper value).
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [5, 10000])
        self.polarization_rate = self.validator.check_float("polarization_rate", polarization_rate, (0.0, 1.0))
        self.strike_factor = self.validator.check_float("strike_factor", strike_factor, (0.0, 5.0))
        self.k_value = self.validator.check_float("k_value", k_value, (0.0, 1.0))
        self.set_parameters(["epoch", "pop_size", "polarization_rate", "strike_factor", "k_value"])
        self.sort_flag = False
        
        self.pti = None  # Will be initialized in before_main_loop

    def before_main_loop(self):
        """
        Initialize PTI vector randomly (Algorithm 1, initialization step)
        PTI ∈ {1, 2, 3} for each agent using PTI_i = round(1 + 2 * rand_i)
        This produces distribution: ~25% for 1, ~50% for 2, ~25% for 3
        """
        u = self.generator.random(self.pop_size)  # uniform(0, 1) for each agent
        pti_raw = 1 + 2 * u  # produces values in [1, 3)
        self.pti = np.round(pti_raw).astype(int)  # round to nearest integer
        self.pti = np.clip(self.pti, 1, 3)  # ensure values are in {1, 2, 3}

    def evolve(self, epoch: int) -> None:
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class
        Implements Algorithm 2 from the paper with PTI-based strategy selection.
        
        Execution order (critical for correct LPA calculation):
        1. Save X_i(t) (current positions before strategy application)
        2. Apply strategies based on PTI to generate X'_i(t) (new positions)
        3. Calculate LPA from X_i(t) and X'_i(t) (intra-iteration change)
        4. Calculate RPA, LPT, RPT, LAD, RAD
        5. Update PTI according to Algorithm 1

        Args:
            epoch (int): The current iteration
        """
        pop_pos = np.array([agent.solution for agent in self.pop])  # X_i(t)
        g_best_pos = self.g_best.solution  # Shape: (n_dims,)
        
        pos_new = pop_pos.copy()
        
        random_indices = self.generator.integers(0, self.pop_size, self.pop_size)
        for idx in range(self.pop_size):
            if random_indices[idx] == idx:
                candidates = list(range(0, idx)) + list(range(idx + 1, self.pop_size))
                if len(candidates) > 0:
                    random_indices[idx] = self.generator.choice(candidates)
        
        mask_strategy1 = (self.pti == 1)  # Foraging/Navigation
        mask_strategy2 = (self.pti == 2)  # Attack/Strike
        mask_strategy3 = (self.pti == 3)  # Defense/Burrow
        
        mask_s1_expanded = mask_strategy1[:, np.newaxis]
        mask_s2_expanded = mask_strategy2[:, np.newaxis]
        mask_s3_expanded = mask_strategy3[:, np.newaxis]
        
        
        random_pop_pos = pop_pos[random_indices]
        v = pop_pos - g_best_pos  # velocity term: (x_i(t) - x_best)
        R_t = random_pop_pos - pop_pos  # random force: (x_r(t) - x_i(t))
        D = self.generator.uniform(-1.0, 1.0, size=(self.pop_size, 1))  # scalar diffusion coefficient per agent
        foraging_pos = g_best_pos - v + D * R_t  # D broadcasts to all dimensions
        pos_new = np.where(mask_s1_expanded, foraging_pos, pos_new)
        
        theta = self.generator.uniform(np.pi, 2 * np.pi, size=self.pop_size)[:, np.newaxis]
        strike_pos = g_best_pos * np.cos(theta)  # element-wise multiplication
        pos_new = np.where(mask_s2_expanded, strike_pos, pos_new)
        
        k = self.generator.uniform(0.0, self.k_value, size=(self.pop_size, 1))  # k ~ U(0, k_value)
        defense_or_shelter = self.generator.random(self.pop_size) < 0.5  # 50% defense, 50% shelter
        defense_or_shelter_expanded = defense_or_shelter[:, np.newaxis]
        defense_pos = np.where(defense_or_shelter_expanded,
                               g_best_pos + k * g_best_pos,  # defense
                               g_best_pos - k * g_best_pos)  # shelter
        pos_new = np.where(mask_s3_expanded, defense_pos, pos_new)
        
        pop_pos_norm = pop_pos / (np.linalg.norm(pop_pos, axis=1, keepdims=True) + 1e-10)
        pos_new_norm = pos_new / (np.linalg.norm(pos_new, axis=1, keepdims=True) + 1e-10)
        dot_product = np.sum(pop_pos_norm * pos_new_norm, axis=1)
        dot_product = np.clip(dot_product, -1.0, 1.0)  # Ensure valid range for arccos
        lpa = np.arccos(dot_product)  # Left Polarization Angle ∈ [0, π]
        
        
        rpa = self.generator.random(self.pop_size) * np.pi  # RPA ∈ [0, π]
        
        pi_8 = np.pi / 8
        pi_38 = 3 * np.pi / 8
        pi_58 = 5 * np.pi / 8
        pi_78 = 7 * np.pi / 8
        
        lpt = np.where(
            (lpa >= pi_38) & (lpa <= pi_58), 1,  # Type 1: 3π/8 ≤ LPA ≤ 5π/8
            np.where(
                ((lpa >= 0) & (lpa <= pi_8)) | ((lpa >= pi_78) & (lpa <= np.pi)), 2,  # Type 2: 0 ≤ LPA ≤ π/8 or 7π/8 ≤ LPA ≤ π
                3  # Type 3: π/8 < LPA < 3π/8 or 5π/8 < LPA < 7π/8
            )
        )
        
        rpt = np.where(
            (rpa >= pi_38) & (rpa <= pi_58), 1,  # Type 1: 3π/8 ≤ RPA ≤ 5π/8
            np.where(
                ((rpa >= 0) & (rpa <= pi_8)) | ((rpa >= pi_78) & (rpa <= np.pi)), 2,  # Type 2: 0 ≤ RPA ≤ π/8 or 7π/8 ≤ RPA ≤ π
                3  # Type 3: π/8 < RPA < 3π/8 or 5π/8 < RPA < 7π/8
            )
        )
        
        
        lad = np.where(
            (lpa >= 0) & (lpa <= pi_8), lpa,  # 0 ≤ LPA ≤ π/8 → LAD = LPA
            np.where(
                (lpa >= pi_78) & (lpa <= np.pi), np.pi - lpa,  # 7π/8 ≤ LPA ≤ π → LAD = π − LPA
                np.where(
                    (lpa >= pi_38) & (lpa <= pi_58), np.abs(np.pi / 2 - lpa),  # 3π/8 ≤ LPA ≤ 5π/8 → LAD = |π/2 − LPA|
                    np.where(
                        (lpa > pi_8) & (lpa < pi_38), np.abs(np.pi / 4 - lpa),  # π/8 < LPA < 3π/8 → LAD = |π/4 − LPA|
                        np.abs(3 * np.pi / 4 - lpa)  # 5π/8 < LPA < 7π/8 → LAD = |3π/4 − LPA|
                    )
                )
            )
        )
        
        rad = np.where(
            (rpa >= 0) & (rpa <= pi_8), rpa,  # 0 ≤ RPA ≤ π/8 → RAD = RPA
            np.where(
                (rpa >= pi_78) & (rpa <= np.pi), np.pi - rpa,  # 7π/8 ≤ RPA ≤ π → RAD = π − RPA
                np.where(
                    (rpa >= pi_38) & (rpa <= pi_58), np.abs(np.pi / 2 - rpa),  # 3π/8 ≤ RPA ≤ 5π/8 → RAD = |π/2 − RPA|
                    np.where(
                        (rpa > pi_8) & (rpa < pi_38), np.abs(np.pi / 4 - rpa),  # π/8 < RPA < 3π/8 → RAD = |π/4 − RPA|
                        np.abs(3 * np.pi / 4 - rpa)  # 5π/8 < RPA < 7π/8 → RAD = |3π/4 − RPA|
                    )
                )
            )
        )
        
        self.pti = np.where(lad < rad, lpt, rpt)

        pop_new = []
        for idx in range(self.pop_size):
            pos_corrected = self.correct_solution(pos_new[idx])
            agent = self.generate_empty_agent(pos_corrected)
            pop_new.append(agent)
        pop_new = self.update_target_for_population(pop_new)

        for agent in pop_new:
            if agent.target is None:
                agent.target = self.get_target(agent.solution)

        self.pop = self.greedy_selection_population(self.pop, pop_new, self.problem.minmax)
