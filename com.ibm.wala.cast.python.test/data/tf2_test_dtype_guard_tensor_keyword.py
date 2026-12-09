# A tensor test given its argument by keyword is not read (wala/ML#1443).
import sys

import tensorflow as tf


def cast(x):
    if tf.is_tensor(x=x) and x.dtype == tf.float64:
        x = tf.cast(x, tf.float32)
    return x


def consume(x):
    assert x.dtype == tf.float32


for v in [tf.ones(3, dtype=tf.float64), tf.ones(3)]:
    consume(cast(v))
