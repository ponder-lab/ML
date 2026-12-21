# A list made by concatenation, `[None] + [None]`, whose elements are then stored at an index the
# analysis cannot read (wala/ML#1546). Each store may replace any of the list's elements
# (wala/ML#1394), so an element read at such an index reads the stored tensors.
import tensorflow as tf


def consume(x):
    assert x.shape == (3, 7) and x.dtype == tf.float32
    return x


def fill(n, j):
    xs = [None] + [None]
    for i in range(n):
        xs[i] = tf.ones([3, 7])
    return consume(xs[j])


fill(int("2"), int("1"))
