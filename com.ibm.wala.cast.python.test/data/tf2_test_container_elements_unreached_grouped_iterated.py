# Test `ContainerElements` where a function the call graph does not reach groups values in a dict of
# lists it builds by a comprehension, `lists[k].append(v)`, then loops over the dict and takes its
# length (wala/ML#1525). A `for` loop over the dict only reads it, so a list keeps its length.
import tensorflow as tf

x = tf.ones([2, 3])
y = tf.zeros([4], tf.int32)


def sink_list(c):
    assert len(c) == 2


def never_called(pairs):
    lists = {k: [] for k, _ in pairs}
    for k, v in pairs:
        lists[k].append(v)
    for k in lists:
        print(k)
    return len(lists)


sink_list([x, y])
