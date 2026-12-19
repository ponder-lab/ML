# Test `ContainerElements` where a function the call graph does not reach updates a dict of lists it
# builds from its parameter before resizing an element, `lists[k].append(v)` (wala/ML#1523). The
# update may add any list, so no list keeps its length.
import tensorflow as tf

x = tf.ones([2, 3])
y = tf.zeros([4], tf.int32)


def sink_list(c):
    assert len(c) == 2


def never_called(other, pairs):
    lists = {k: [] for k, _ in pairs}
    lists.update(other)
    for k, v in pairs:
        lists[k].append(v)


sink_list([x, y])
