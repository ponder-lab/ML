# `np.vstack` folded over the `groups` of a tuple of observations in a class method that builds a
# new observation from the result, reached through a module-level `stack` function, with tuples of
# two and three observations (wala/ML#1507).
import numpy as np


def consume(t):
    pass


class Observations:
    def __init__(self, n_trial, groups=None):
        if groups is None:
            groups = np.zeros([n_trial, 1], dtype=np.int32)
        self.groups = self._check_groups(groups)

    def _check_groups(self, groups):
        groups = groups.astype(np.int32)
        consume(groups)
        return groups

    @classmethod
    def stack(cls, trials_list):
        groups = trials_list[0].groups
        n_trial = 0
        for i_trials in trials_list[1:]:
            groups = np.vstack((groups, i_trials.groups))
        return Observations(n_trial, groups=groups)


def stack(trials_list):
    return trials_list[0].stack(trials_list)


novice = Observations(50, groups=np.zeros([50, 1]))
expert = Observations(50, groups=np.ones([50, 1]))
both = stack((novice, expert))
assert both.groups.shape == (100, 1)
small = Observations(5)
three = stack((small, Observations(5), Observations(5)))
assert three.groups.shape == (15, 1)
