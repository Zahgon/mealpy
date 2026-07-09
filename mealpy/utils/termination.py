#!/usr/bin/env python

from mealpy.utils.logger import Logger
from mealpy.utils.validator import Validator


class Termination:

    def __init__(self, max_epoch=None, max_fe=None, max_time=None, max_early_stop=None, **kwargs):
        self.max_epoch = max_epoch
        self.max_fe = max_fe
        self.max_time = max_time
        self.max_early_stop = max_early_stop
        self.epsilon = 1e-10
        self.__set_keyword_arguments(kwargs)
        self.validator = Validator(log_to="console", log_file=None)
        self.name, self.message, self.log_to, self.log_file = "Termination", "", None, None
        self.__set_condition(self.max_epoch, self.max_fe, self.max_time, self.max_early_stop)
        self.logger = Logger(self.log_to, log_file=self.log_file).create_logger(name=f"{__name__}.{__class__.__name__}",
                                    format_str='%(asctime)s, %(levelname)s, %(name)s [line: %(lineno)d]: %(message)s')
        self.logger.propagate = False



    def get_name(self):
        return self.name

    def set_start_values(self, start_epoch, start_fe, start_time, start_threshold):
        self.start_epoch = start_epoch
        self.start_fe = start_fe
        self.start_time = start_time
        self.start_threshold = start_threshold

    def should_terminate(self, current_epoch, current_fe, current_time, current_threshold):
        if self.max_epoch is not None and current_epoch >= self.max_epoch:
            self.message = "Stopping criterion with maximum number of epochs/generations/iterations (MG) occurred. End program!"
            return True
        if self.max_fe is not None and current_fe >= self.max_fe:
            self.message = "Stopping criterion with maximum number of function evaluations (FE) occurred. End program!"
            return True
        if self.max_time is not None and current_time - self.start_time >= self.max_time:
            self.message = "Stopping criterion with maximum running time/time bound (TB) (seconds) occurred. End program!"
            return True
        if self.max_early_stop is not None and current_threshold >= self.max_early_stop:
            self.message = "Stopping criterion with early stopping (ES) (fitness-based) occurred. End program!"
            return True
        return False
