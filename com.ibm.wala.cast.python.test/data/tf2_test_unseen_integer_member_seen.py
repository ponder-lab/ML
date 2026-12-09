# Test https://github.com/wala/ML/issues/1430: a value read from a list by its position, where
# every write of that position is seen, decides an isinstance guard on it.
import tensorflow as tf


def consume(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (3,)
    assert t.dtype == tf.float32


def f(pair):
    x, n = pair
    if isinstance(x, tf.sparse.SparseTensor):
        x = tf.sparse.reorder(x)
    consume(x)


f([tf.zeros([3]), 1])
