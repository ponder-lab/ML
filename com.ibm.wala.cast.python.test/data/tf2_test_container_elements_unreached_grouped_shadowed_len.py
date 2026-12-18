# Test `ContainerElements` where a function the call graph does not reach groups values in a dict of
# lists it builds by a comprehension, `lists[k].append(v)`, after passing the dict to a function of
# the program named `len` (wala/ML#1523). That function stores a list the body doesn't build in the
# dict, so no list keeps its length.
import tensorflow as tf

x = tf.ones([2, 3])
y = tf.zeros([4], tf.int32)
shared = [x]


def sink_list(c):
    assert c[1] is y


def len(c):
    c["k"] = shared
    return 1


def never_called(pairs):
    lists = {k: [] for k, _ in pairs}
    len(lists)
    for k, v in pairs:
        lists[k].append(v)


len({})
sink_list([x, y])
