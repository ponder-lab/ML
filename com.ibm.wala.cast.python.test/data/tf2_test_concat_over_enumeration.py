# Test: a `tf.concat` of three elements with five possible batches each has 125 combinations, more
# than the analysis enumerates, so the elements read unknown (wala/ML#1503).
import sys

import tensorflow as tf


def consume(t):
    assert t.shape[1] == 9


def pick(n):
    if n == 1:
        return tf.ones([1, 3])
    if n == 2:
        return tf.ones([2, 3])
    if n == 3:
        return tf.ones([3, 3])
    if n == 4:
        return tf.ones([4, 3])
    return tf.ones([5, 3])


v = pick(len(sys.argv))
consume(tf.concat([v, v, v], axis=1))
