# Test: a constant integer subscript of a tensor a caller unpacks from the tuple a function returns
# peels its leading axis (wala/ML#1478).
import tensorflow as tf


def consume(t):
    return t


def make():
    t = tf.ones((3, 4))
    return t, t * 2.0


_, y = make()
row = y[0]
assert row.shape == (4,) and row.dtype == tf.float32
consume(row)
