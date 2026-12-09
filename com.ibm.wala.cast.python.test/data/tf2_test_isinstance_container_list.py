# Test https://github.com/wala/ML/issues/1432: an isinstance test against list: a list literal is a
# list, so only the arm that stacks it is taken.
import tensorflow as tf


def consume(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (2, 3)
    assert t.dtype == tf.float32


def to_tensor(data):
    if isinstance(data, list):
        return tf.stack(data)
    return tf.zeros([5])


consume(to_tensor([tf.zeros([3]), tf.ones([3])]))
