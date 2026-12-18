# Test `ContainerElements` where a function the call graph does not reach groups values in a dict it
# builds by `dict()` and fills with lists it builds, `lists[k].append(v)` (wala/ML#1523). Every
# element of the dict is a list the body builds, so a list keeps its length.
import tensorflow as tf

x = tf.ones([2, 3])
y = tf.zeros([4], tf.int32)


def sink_list(c):
    assert len(c) == 2


def never_called(pairs):
    lists = dict()
    for k, _ in pairs:
        lists[k] = []
    for k, v in pairs:
        lists[k].append(v)
    return lists


sink_list([x, y])
