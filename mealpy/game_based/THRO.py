#!/usr/bin/env python

import numpy as np
from mealpy.optimizer import Optimizer


class OriginalTHRO(Optimizer):
    def __init__(self, epoch: int = 10000, pop_size: int = 100, **kwargs: object) -> None:
        """
        Args:
            epoch (int): maximum number of iterations, default = 10000
            pop_size (int): number of population size, default = 100
        """
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [10, 10000])
        self.set_parameters(["epoch", "pop_size"])
        self.sort_flag = False
        self.is_parallelizable = False

    def before_main_loop(self):
        self.n_pop = self.pop_size // 2
        self.pop_tianji = self.pop[:self.n_pop]
        self.pop_king = self.pop[self.n_pop:]

    def evolve(self, epoch):
        """
        The main operations (equations) of algorithm. Inherit from Optimizer class

        Args:
            epoch (int): The current iteration
        """
        
        self.pop = self.rng.sample(self.pop, len(self.pop))
        self.pop_tianji = self.pop[:self.n_pop].copy()
        self.pop_king = self.pop[self.n_pop:].copy()
        
        self.pop_tianji = self.get_sorted_population(self.pop_tianji, self.problem.minmax)
        self.pop_king = self.get_sorted_population(self.pop_king, self.problem.minmax)

        t_b = np.zeros((self.n_pop, self.problem.n_dims))
        k_b = np.zeros((self.n_pop, self.problem.n_dims))

        for idx in range(self.n_pop):
            rand_dim = self.generator.permutation(self.problem.n_dims)
            rand_num = int(np.ceil(np.sin(np.pi / 2 * self.generator.random()) * self.problem.n_dims))
            t_b[idx, rand_dim[:rand_num]] = 1

            rand_dim = self.generator.permutation(self.problem.n_dims)
            rand_num = int(np.ceil(np.sin(np.pi / 2 * self.generator.random()) * self.problem.n_dims))
            k_b[idx, rand_dim[:rand_num]] = 1
            
        p = 1 - epoch / self.epoch

        tianji_slowest_id = self.n_pop - 1
        tianji_fastest_id = 0
        king_slowest_id = self.n_pop - 1
        king_fastest_id = 0

        for idx in range(self.n_pop):
            tianji_alpha = 1 + np.round(0.5 * (0.5 + self.generator.random())) * self.generator.standard_normal()
            t_beta = np.round(0.5 * (0.1 + self.generator.random())) * self.generator.standard_normal()
            king_alpha = 1 + np.round(0.5 * (0.5 + self.generator.random())) * self.generator.standard_normal()
            k_beta = np.round(0.5 * (0.1 + self.generator.random())) * self.generator.standard_normal()

            tianji_r = self.get_levy_flight_step(beta=1.5, multiplier=1, size=None, case=-1) * t_b[idx]
            king_r = self.get_levy_flight_step(beta=1.5, multiplier=1, size=None, case=-1) * k_b[idx]

            fit_t = self.pop_tianji[tianji_slowest_id].target.fitness
            fit_k = self.pop_king[king_slowest_id].target.fitness
            if self.problem.minmax == "min":
                if fit_t < fit_k:
                    case = 1
                elif fit_t > fit_k:
                    case = 2
                else:
                    case = 3
            else:
                if fit_t > fit_k:
                    case = 1
                elif fit_t < fit_k:
                    case = 2
                else:
                    case = 3

            tianji_mean = np.mean([agent.solution for agent in self.pop_tianji], axis=0)
            king_mean = np.mean([agent.solution for agent in self.pop_king], axis=0)

            if case == 1:
                pos_new = ((p * self.pop_tianji[tianji_slowest_id].solution + (1 - p) * self.pop_tianji[0].solution) +
                                  tianji_r * (self.pop_tianji[0].solution - self.pop_tianji[tianji_slowest_id].solution +
                                         p * (tianji_mean - king_mean))) * tianji_alpha + t_beta
                pos_new = self.correct_solution(pos_new)
                agent = self.generate_agent(pos_new)
                if self.compare_target(agent.target, self.pop_tianji[tianji_slowest_id].target, self.problem.minmax):
                    self.pop_tianji[tianji_slowest_id] = agent

                pos_new = ((p * self.pop_king[king_slowest_id].solution + (1 - p) * self.pop_tianji[tianji_slowest_id].solution) +
                                king_r * (self.pop_tianji[tianji_slowest_id].solution - self.pop_king[king_slowest_id].solution +
                                       p * (tianji_mean - king_mean))) * king_alpha + k_beta
                pos_new = self.correct_solution(pos_new)
                agent = self.generate_agent(pos_new)
                if self.compare_target(agent.target, self.pop_king[king_slowest_id].target, self.problem.minmax):
                    self.pop_king[king_slowest_id] = agent

                tianji_slowest_id = max(0, tianji_slowest_id - 1)
                king_slowest_id = max(0, king_slowest_id - 1)

            elif case == 2:
                tr1 = self.generator.choice(list(set(range(self.n_pop)) - {tianji_slowest_id}))
                pos_new = ((p * self.pop_tianji[tianji_slowest_id].solution + (1 - p) * self.pop_tianji[tr1].solution) +
                                  tianji_r * (self.pop_tianji[tr1].solution - self.pop_tianji[tianji_slowest_id].solution +
                                         p * (tianji_mean - king_mean))) * tianji_alpha + t_beta
                pos_new = self.correct_solution(pos_new)
                agent = self.generate_agent(pos_new)
                if self.compare_target(agent.target, self.pop_tianji[tianji_slowest_id].target, self.problem.minmax):
                    self.pop_tianji[tianji_slowest_id] = agent

                pos_new = ((p * self.pop_king[king_fastest_id].solution + (1 - p) * self.pop_king[0].solution) +
                                king_r * (self.pop_king[0].solution - self.pop_king[king_fastest_id].solution +
                                       p * (tianji_mean - king_mean))) * king_alpha + k_beta
                pos_new = self.correct_solution(pos_new)
                agent = self.generate_agent(pos_new)
                if self.compare_target(agent.target, self.pop_king[king_fastest_id].target, self.problem.minmax):
                    self.pop_king[king_fastest_id] = agent

                tianji_slowest_id = max(0, tianji_slowest_id - 1)
                king_fastest_id = min(self.n_pop - 1, king_fastest_id + 1)

            else:  # Equal slowest speeds
                fit_t = self.pop_tianji[tianji_fastest_id].target.fitness
                fit_k = self.pop_king[king_fastest_id].target.fitness
                if self.problem.minmax == "min":
                    if fit_t < fit_k:
                        case_fast = 1
                    elif fit_t > fit_k:
                        case_fast = 2
                    else:
                        case_fast = 3
                else:
                    if fit_t > fit_k:
                        case_fast = 1
                    elif fit_t < fit_k:
                        case_fast = 2
                    else:
                        case_fast = 3

                if case_fast == 1:
                    pos_new = ((p * self.pop_tianji[tianji_fastest_id].solution + (1 - p) * self.pop_tianji[0].solution) +
                                      tianji_r * (self.pop_tianji[0].solution - self.pop_tianji[tianji_fastest_id].solution +
                                             p * (tianji_mean - king_mean))) * tianji_alpha + t_beta
                    pos_new = self.correct_solution(pos_new)
                    agent = self.generate_agent(pos_new)
                    if self.compare_target(agent.target, self.pop_tianji[tianji_fastest_id].target, self.problem.minmax):
                        self.pop_tianji[tianji_fastest_id] = agent

                    pos_new = ((p * self.pop_king[king_fastest_id].solution + (1 - p) * self.pop_tianji[tianji_fastest_id].solution) +
                                    king_r * (self.pop_tianji[tianji_fastest_id].solution - self.pop_king[king_fastest_id].solution +
                                           p * (tianji_mean - king_mean))) * king_alpha + k_beta
                    pos_new = self.correct_solution(pos_new)
                    agent = self.generate_agent(pos_new)
                    if self.compare_target(agent.target, self.pop_king[king_fastest_id].target, self.problem.minmax):
                        self.pop_king[king_fastest_id] = agent

                    tianji_fastest_id = min(self.n_pop - 1, tianji_fastest_id + 1)
                    king_fastest_id = min(self.n_pop - 1, king_fastest_id + 1)

                elif case_fast == 2:
                    tr2 = self.generator.choice(list(set(range(self.n_pop)) - {tianji_fastest_id}))

                    pos_new = ((p * self.pop_tianji[tianji_slowest_id].solution + (1 - p) * self.pop_tianji[tr2].solution) +
                                      tianji_r * (self.pop_tianji[tr2].solution - self.pop_tianji[tianji_slowest_id].solution +
                                             p * (tianji_mean - king_mean))) * tianji_alpha + t_beta
                    pos_new = self.correct_solution(pos_new)
                    agent = self.generate_agent(pos_new)
                    if self.compare_target(agent.target, self.pop_tianji[tianji_slowest_id].target, self.problem.minmax):
                        self.pop_tianji[tianji_slowest_id] = agent

                    pos_new = ((p * self.pop_king[king_fastest_id].solution + (1 - p) * self.pop_king[0].solution) +
                                    king_r * (self.pop_king[0].solution - self.pop_king[king_fastest_id].solution +
                                           p * (tianji_mean - king_mean))) * king_alpha + k_beta
                    pos_new = self.correct_solution(pos_new)
                    agent = self.generate_agent(pos_new)
                    if self.compare_target(agent.target, self.pop_king[king_fastest_id].target, self.problem.minmax):
                        self.pop_king[king_fastest_id] = agent

                    tianji_slowest_id = max(0, tianji_slowest_id - 1)
                    king_fastest_id = min(self.n_pop - 1, king_fastest_id + 1)

                else:
                    tr3 = self.generator.choice(list(set(range(self.n_pop)) - {tianji_slowest_id}))

                    pos_new = ((p * self.pop_tianji[tianji_slowest_id].solution + (1 - p) * self.pop_tianji[tr3].solution) +
                                      tianji_r * (self.pop_tianji[tr3].solution - self.pop_tianji[tianji_slowest_id].solution +
                                             p * (tianji_mean - king_mean))) * tianji_alpha + t_beta
                    pos_new = self.correct_solution(pos_new)
                    agent = self.generate_agent(pos_new)
                    if self.compare_target(agent.target, self.pop_tianji[tianji_slowest_id].target, self.problem.minmax):
                        self.pop_tianji[tianji_slowest_id] = agent

                    pos_new = ((p * self.pop_king[king_fastest_id].solution + (1 - p) * self.pop_king[0].solution) +
                                    king_r * (self.pop_king[0].solution - self.pop_king[king_fastest_id].solution +
                                           p * (tianji_mean - king_mean))) * king_alpha + k_beta
                    pos_new = self.correct_solution(pos_new)
                    agent = self.generate_agent(pos_new)
                    if self.compare_target(agent.target, self.pop_king[king_fastest_id].target, self.problem.minmax):
                        self.pop_king[king_fastest_id] = agent

                    tianji_slowest_id = max(0, tianji_slowest_id - 1)
                    king_fastest_id = min(self.n_pop - 1, king_fastest_id + 1)

        self.update_global_best_agent(self.pop_tianji + self.pop_king, save=False)

        best_tianji = self.get_best_agent(self.pop_tianji, self.problem.minmax)
        best_king = self.get_best_agent(self.pop_king, self.problem.minmax)

        for idx in range(self.n_pop):
            pos_new = self.pop_tianji[idx].solution
            for jdx in range(self.problem.n_dims):
                if self.generator.random() > 0.5:       # Levy flight based training
                    tr4, tr5 = self.generator.choice(list(set(range(self.n_pop)) - {idx}), size=2, replace=False)
                    lt = self.get_levy_flight_step(beta=1.5, multiplier=0.2, size=None, case=-1)
                    pos_new[jdx] = pos_new[jdx] + lt * (self.pop_tianji[tr4].solution[jdx] - self.pop_tianji[tr5].solution[jdx])
                else:        # Best-guided training
                    mt = 0.5 * (1 + 0.001 * (1 - epoch / self.epoch) ** 2 * np.sin(np.pi * self.generator.random()))
                    pos_new[jdx] = best_tianji.solution[jdx] + mt * (best_tianji.solution[jdx] - pos_new[jdx])
            pos_new = self.correct_solution(pos_new)
            agent = self.generate_agent(pos_new)
            if self.compare_target(agent.target, self.pop_tianji[idx].target, self.problem.minmax):
                self.pop_tianji[idx] = agent

            pos_new = self.pop_tianji[idx].solution
            for jdx in range(self.problem.n_dims):
                if self.generator.random() > 0.5:       # Levy flight based training
                    kr1, kr2 = self.generator.choice(list(set(range(self.n_pop)) - {idx}), size=2, replace=False)
                    lk = self.get_levy_flight_step(beta=1.5, multiplier=0.2, size=None, case=-1)
                    pos_new[jdx] = pos_new[jdx] + lk * (self.pop_king[kr1].solution[jdx] - self.pop_king[kr2].solution[jdx])
                else:       # Best-guided training
                    mk = 0.5 * (1 + 0.001 * (1 - epoch / self.epoch) ** 2 * np.sin(np.pi * self.generator.random()))
                    pos_new[jdx] = best_king.solution[jdx] + mk * (best_king.solution[jdx] - pos_new[jdx])
            pos_new = self.correct_solution(pos_new)
            agent = self.generate_agent(pos_new)
            if self.compare_target(agent.target, self.pop_king[idx].target, self.problem.minmax):
                self.pop_king[idx] = agent

        self.pop = self.pop_tianji + self.pop_king
