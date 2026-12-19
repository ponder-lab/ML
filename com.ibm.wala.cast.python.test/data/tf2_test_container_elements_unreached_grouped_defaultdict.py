# Test `ContainerElements` where a function the call graph does not reach groups values in a
# `defaultdict(list)`, `lists[k].append(v)` (wala/ML#1523). Every element of the dict is a list the
# body builds, so a list keeps its length.
from collections import defaultdict

import tensorflow as tf

x = tf.ones([2, 3])
y = tf.zeros([4], tf.int32)


def sink_list(c):
    assert len(c) == 2


def never_called(pairs):
    lists = defaultdict(list)
    for k, v in pairs:
        lists[k].append(v)
    return lists


sink_list([x, y])
