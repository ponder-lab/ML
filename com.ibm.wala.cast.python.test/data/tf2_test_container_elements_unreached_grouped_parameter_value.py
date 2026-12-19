# Test `ContainerElements` where a function the call graph does not reach resizes an element of a dict
# it builds holding its parameter, `lists[k].append(v)` (wala/ML#1523). The parameter may be any
# list, so no list keeps its length.
import tensorflow as tf

x = tf.ones([2, 3])
y = tf.zeros([4], tf.int32)


def sink_list(c):
    assert len(c) == 2


def never_called(a, pairs):
    lists = {k: a for k, _ in pairs}
    for k, v in pairs:
        lists[k].append(v)


sink_list([x, y])
