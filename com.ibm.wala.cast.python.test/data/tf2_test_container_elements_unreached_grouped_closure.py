# Test `ContainerElements` where a function the call graph does not reach stores its parameter in a `defaultdict(list)` through a nested function and resizes an element, `lists[0].append(1)` (wala/ML#1523).
# The element is the parameter, which may be any list, so no list keeps its length.
from collections import defaultdict

import tensorflow as tf

x = tf.ones([2, 3])
y = tf.zeros([4], tf.int32)


def sink_list(c):
    assert len(c) == 2


def never_called(pairs, a):
    lists = defaultdict(list)

    def put(k):
        lists[k] = a

    put(0)
    lists[0].append(1)


sink_list([x, y])
