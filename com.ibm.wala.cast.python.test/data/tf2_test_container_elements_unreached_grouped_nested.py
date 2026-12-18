# Test `ContainerElements` where a function the call graph does not reach resizes an element of an element of a display holding its parameter, `lists[0][0].append(1)` (wala/ML#1523).
# That element is the parameter, which may be any list, so no list keeps its length.
from collections import defaultdict

import tensorflow as tf

x = tf.ones([2, 3])
y = tf.zeros([4], tf.int32)


def sink_list(c):
    assert len(c) == 2


def never_called(pairs, a):
    lists = [[a]]
    lists[0][0].append(1)


sink_list([x, y])
