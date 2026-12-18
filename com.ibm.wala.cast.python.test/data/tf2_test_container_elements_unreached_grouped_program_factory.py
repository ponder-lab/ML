# Test `ContainerElements` where a function the call graph does not reach groups values in a
# `defaultdict` whose factory is a function of the program, `lists[k].append(v)` (wala/ML#1523). The
# factory may return any list, so no list keeps its length.
from collections import defaultdict

import tensorflow as tf

x = tf.ones([2, 3])
y = tf.zeros([4], tf.int32)
shared = [x]


def sink_list(c):
    assert len(c) == 2


def make():
    return shared


def never_called(pairs):
    lists = defaultdict(make)
    for k, v in pairs:
        lists[k].append(v)


sink_list([x, y])
