# Test `ContainerElements` where a function the call graph does not reach groups values in a dict
# made by a function of the program named `defaultdict`, `lists[k].append(v)` (wala/ML#1523). That
# function may return a dict of any lists, so no list keeps its length.
import tensorflow as tf

x = tf.ones([2, 3])
y = tf.zeros([4], tf.int32)
shared = {"k": [x]}


def sink_list(c):
    assert len(c) == 2


def defaultdict(factory):
    return shared


def never_called(pairs):
    lists = defaultdict(list)
    for k, v in pairs:
        lists[k].append(v)


defaultdict(list)
sink_list([x, y])
