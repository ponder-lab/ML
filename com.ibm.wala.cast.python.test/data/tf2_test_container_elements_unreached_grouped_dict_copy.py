# Test `ContainerElements` where a function the call graph does not reach copies its parameter with `dict(pairs)` and resizes an element, `lists[k].append(v)` (wala/ML#1523).
# The copy holds its parameter's values, which may be any list, so no list keeps its length.
from collections import defaultdict

import tensorflow as tf

x = tf.ones([2, 3])
y = tf.zeros([4], tf.int32)


def sink_list(c):
    assert len(c) == 2


def never_called(pairs, a):
    lists = dict(pairs)
    for k, v in pairs:
        lists[k].append(v)


sink_list([x, y])
