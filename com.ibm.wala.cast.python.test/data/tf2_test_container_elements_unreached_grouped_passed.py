# Test `ContainerElements` where a function the call graph does not reach passes a dict of lists it
# builds to another function before resizing an element, `lists[k].append(v)` (wala/ML#1523). That
# function may store any list in the dict, so no list keeps its length.
import tensorflow as tf

x = tf.ones([2, 3])
y = tf.zeros([4], tf.int32)


def sink_list(c):
    assert len(c) == 2


def fill(lists, a):
    lists["k"] = a


def never_called(a, pairs):
    lists = {k: [] for k, _ in pairs}
    fill(lists, a)
    for k, v in pairs:
        lists[k].append(v)


sink_list([x, y])
