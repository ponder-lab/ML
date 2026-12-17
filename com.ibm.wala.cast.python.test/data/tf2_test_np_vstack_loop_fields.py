# `np.vstack` folded over the `groups` fields of a tuple of objects in a loop, as a class method,
# with tuples of two and three objects (wala/ML#1507).
import numpy as np


def consume(t):
    pass


class Trials:
    def __init__(self, groups):
        self.groups = groups
        consume(groups)

    @classmethod
    def stack(cls, trials_list):
        groups = trials_list[0].groups
        for trials in trials_list[1:]:
            groups = np.vstack((groups, trials.groups))
        return Trials(groups)


novice = Trials(np.zeros([50, 1], dtype=np.int32))
expert = Trials(np.ones([50, 1], dtype=np.int32))
both = Trials.stack((novice, expert))
assert both.groups.shape == (100, 1)
small = [Trials(np.zeros([5, 1], dtype=np.int32)) for _ in range(3)]
three = Trials.stack((small[0], small[1], small[2]))
assert three.groups.shape == (15, 1)
