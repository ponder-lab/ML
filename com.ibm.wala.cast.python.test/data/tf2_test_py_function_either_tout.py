# A `Tout` that may be either of two lists gives each position the dtypes of both (wala/ML#1436).
import sys

import tensorflow as tf


def consume(z):
    assert z.dtype == tf.float32


def pair(x):
    return [tf.cast(x, tf.float32), tf.cast(x, tf.int32)]


tout = [tf.float32, tf.int32] if len(sys.argv) < 100 else [tf.int32, tf.float32]
first, second = tf.py_function(pair, [tf.constant(1)], tout)
consume(first)
