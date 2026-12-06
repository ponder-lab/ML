import json

import numpy as np
import tensorflow as tf


def f(x):
    assert x.dtype == tf.int64


def build(flag):
    parts = []
    if flag:
        index = tf.cast(tf.fill([3], 0), tf.int64)
    else:
        parts.append(np.full([3], 1, dtype=np.int32))
        parts.extend(json.loads("[[1, 2]]"))
        index = np.concatenate(parts, axis=0)
    return index


f(build(tf.is_tensor(np.zeros([1]))))
