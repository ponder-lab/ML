import numpy as np
import tensorflow as tf


def f(x):
    assert x.dtype == np.int32


def build(n, flag):
    parts = []
    if flag:
        index = tf.cast(tf.fill([3], 0), tf.int32)
    else:
        for i in range(n):
            parts.append(np.full([3], i, dtype=np.int32))
        index = np.concatenate(parts, axis=0)
    return index


f(build(2, tf.is_tensor(np.zeros([1]))))
