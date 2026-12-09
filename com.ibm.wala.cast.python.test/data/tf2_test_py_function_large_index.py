# A read of the list a `tf.py_function` returns at an index past an int's range, in an arm that never runs, leaves the list's own tensors readable (wala/ML#1451).
import sys

import tensorflow as tf


def consume(z):
    assert z.dtype == tf.float32


def pair(x):
    return [tf.cast(x, tf.float32), tf.cast(x, tf.int64)]


out = tf.py_function(pair, [tf.constant(1)], [tf.float32, tf.int64])
if len(sys.argv) > 100:
    print(out[10000000000])
consume(out[0])
