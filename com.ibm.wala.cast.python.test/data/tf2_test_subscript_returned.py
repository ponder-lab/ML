# Test: a constant integer subscript of a tensor a function returns peels its leading axis
# (wala/ML#1478).
import tensorflow as tf


def consume(t):
    return t


def make():
    return tf.ones((3, 4))


x = make()
row = x[0]
assert row.shape == (4,) and row.dtype == tf.float32
consume(row)
