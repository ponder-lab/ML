# Test https://github.com/wala/ML/issues/1562: a reduction with `keepdims=True` over an axis list
# the analysis can't read keeps its rank, so a subtraction that broadcasts it keeps the larger
# shape.
import tensorflow as tf


def consume(x):
    assert x.shape == (1, 3, 5)
    assert x.dtype == tf.float32


x = tf.ones([4, 3, 5])
axes = list(range(3))
del axes[-1]
m = tf.reduce_mean(x, axes, keepdims=True)
m2 = tf.reduce_mean(m, axis=0, keepdims=True)
consume(tf.reduce_mean(x, axis=0, keepdims=True) - tf.square(m2))
