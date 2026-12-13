# Test: an element unpacked from a list a comprehension builds is the tensor the comprehension's
# body produces, so a constant integer subscript of it, after the function returns it, peels its
# leading axis (wala/ML#1478).
import tensorflow as tf


def consume(t):
    return t


def make():
    outputs = [tf.ones((1, 3, 4)) * k for k in (1.0, 2.0)]
    a, b = outputs
    return a, b


_, y = make()
row = y[0]
assert row.shape == (3, 4) and row.dtype == tf.float32
consume(row)
