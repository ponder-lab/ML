# Test: a `tf.concat` of a value with several possible batches, whose pairings outnumber the
# composition cap while the pairings that can run do not (wala/ML#1503).
import sys

import tensorflow as tf


def consume(t):
    assert t.shape[1] == 6


def pick(n):
    if n == 1:
        return tf.ones([1, 3])
    if n == 2:
        return tf.ones([2, 3])
    return tf.ones([4, 3])


v = pick(len(sys.argv))
consume(tf.concat([v, v], axis=1))
