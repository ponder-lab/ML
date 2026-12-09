# A float64 tensor a helper casts under a dtype test reaches its caller as float32 (wala/ML#1443).
import numpy as np
import tensorflow as tf


def cast(x):
    if isinstance(x, np.ndarray) and x.dtype == np.float64:
        x = x.astype(np.float32)
    elif tf.is_tensor(x) and x.dtype == tf.float64:
        x = tf.cast(x, tf.float32)
    return x


def consume(x):
    assert x.shape == (3,) and x.dtype == tf.float32


consume(cast(tf.ones([3], dtype=tf.float64)))
