# `np.vstack` folded over a tuple's elements in a loop: the result's leading size is the sum of the
# elements' leading sizes, so two 50-row arrays give 100 rows
# (wala/ML#1507).
import numpy as np


def consume(t):
    pass


def stack(trials_list):
    groups = trials_list[0]
    for trials in trials_list[1:]:
        groups = np.vstack((groups, trials))
    return groups


novice = np.zeros([50, 1], dtype=np.int32)
expert = np.ones([50, 1], dtype=np.int32)
stacked = stack((novice, expert))
assert stacked.shape == (100, 1) and stacked.dtype == np.int32
consume(stacked)
