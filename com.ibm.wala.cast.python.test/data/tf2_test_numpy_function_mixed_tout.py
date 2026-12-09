# A `Tout` that may be a single dtype or a list returns a tensor of the single dtype's type, as the list gives a list (wala/ML#1436).
import sys

import numpy as np
import tensorflow as tf


def consume(z):
    assert z.dtype == tf.int32


def count(x):
    return np.int32(len(x))


tout = tf.int32 if len(sys.argv) < 100 else [tf.float32, tf.int64]
consume(tf.numpy_function(count, [np.ones(3)], tout))
