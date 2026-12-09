# Test https://github.com/wala/ML/issues/1432: an isinstance test against list: tf.py_function
# returns a list for a list of output types, although its summary allocates a tensor, so the arm for
# a list is kept.
import tensorflow as tf


def consume(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (3,)
    assert t.dtype == tf.float32


def pair(x):
    return x, x + 1.0


results = tf.py_function(pair, [tf.zeros([3])], Tout=[tf.float32, tf.float32])
if isinstance(results, list):
    consume(results[0])
