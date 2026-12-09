# Test https://github.com/wala/ML/issues/1432: an isinstance test against list: an instance of a
# subclass of list is a list, so the test is not decided for an object the program's class makes.
import tensorflow as tf


class Pair(list):
    pass


def consume(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (2, 3)
    assert t.dtype == tf.float32


def to_tensor(data):
    if isinstance(data, list):
        return tf.zeros([2, 3])
    return tf.zeros([5])


consume(to_tensor(Pair([tf.zeros([3]), tf.ones([3])])))
