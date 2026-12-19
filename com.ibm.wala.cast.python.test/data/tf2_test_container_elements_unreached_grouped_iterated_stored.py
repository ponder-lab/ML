# Test `ContainerElements` where a function the call graph does not reach loops over a dict of lists
# it builds by a comprehension and stores a list it doesn't build under each key, then groups values
# in it, `lists[k].append(v)` (wala/ML#1525). The dict may hold that list, so no list keeps its
# length.
import tensorflow as tf

x = tf.ones([2, 3])
y = tf.zeros([4], tf.int32)
shared = [x]


def sink_list(c):
    assert c[1] is y


def never_called(pairs):
    lists = {k: [] for k, _ in pairs}
    for k in lists:
        lists[k] = shared
    for k, v in pairs:
        lists[k].append(v)


sink_list([x, y])
