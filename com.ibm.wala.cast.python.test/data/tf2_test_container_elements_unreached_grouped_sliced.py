# Test `ContainerElements` where a function the call graph does not reach slices its parameter, `pairs[:]`, and resizes an element, `lists[0].append(1)` (wala/ML#1523).
# The slice holds its operand's elements, which may be any list, so no list keeps its length.
from collections import defaultdict

import tensorflow as tf

x = tf.ones([2, 3])
y = tf.zeros([4], tf.int32)


def sink_list(c):
    assert len(c) == 2


def never_called(pairs, a):
    lists = pairs[:]
    lists[0].append(1)


sink_list([x, y])
