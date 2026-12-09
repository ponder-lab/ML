# Test https://github.com/wala/ML/issues/1432: an isinstance test against list: an array np.zeros
# makes is never a list, so the arm that casts a list is ruled out.
import numpy as np
import tensorflow as tf


def consume(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (3,)
    assert t.dtype == tf.float32


def to_tensor(data):
    if isinstance(data, list):
        data = tf.cast(data, tf.int64)
    return tf.convert_to_tensor(data)


consume(to_tensor(np.zeros([3], dtype=np.float32)))
