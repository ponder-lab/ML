# Test https://github.com/wala/ML/issues/1432: an isinstance test against list: a cast is a tensor,
# never a list, so the arm that casts a list is ruled out.
import tensorflow as tf


def consume(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (3,)
    assert t.dtype == tf.float32


def to_tensor(data):
    if isinstance(data, list):
        data = tf.cast(data, tf.int64)
    return data


consume(to_tensor(tf.cast(tf.zeros([3], tf.int32), tf.float32)))
