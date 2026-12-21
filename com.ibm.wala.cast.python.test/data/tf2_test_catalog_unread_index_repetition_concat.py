# A list made by repetition, `[None] * 2`, whose elements are then stored at an index the analysis
# cannot read (wala/ML#1546). Each store may replace any of the list's elements (wala/ML#1394), so a
# concatenation of the list reads the stored tensors.
import tensorflow as tf


def consume(x):
    assert x.shape == (6, 7) and x.dtype == tf.float32
    return x


def fill(n):
    xs = [None] * 2
    for i in range(n):
        xs[i] = tf.ones([3, 7])
    return consume(tf.concat(xs, 0))


fill(int("2"))
