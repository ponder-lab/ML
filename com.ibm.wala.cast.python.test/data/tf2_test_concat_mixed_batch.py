# Test: a `tf.concat` of a value that may have a data-dependent batch or a fixed one the analysis
# cannot compute keeps both batches (wala/ML#1501).
import sys

import tensorflow as tf


def consume(t):
    assert t.shape[1] == 6


def join(v):
    consume(tf.concat([v, v], axis=1))


x = tf.ones([4, 3])
masked = tf.boolean_mask(x, x[:, 0] > 0)
fixed = tf.ones([len(sys.argv) + 1, 3])
join(masked if len(sys.argv) > 5 else fixed)
