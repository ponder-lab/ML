# Test: a field of a tuple subscripted off `tuple(zip(xs, ys))`, where `xs` and `ys` are list
# literals. The tuple at position 1 holds the elements at position 1 (wala/ML#1486).
import tensorflow as tf


def consume(t):
    pass


def f():
    xs = [tf.ones((2, 3)), tf.ones((4, 5))]
    ys = [tf.zeros((6,), tf.int32), tf.zeros((7,), tf.int32)]
    pairs = tuple(zip(xs, ys))
    y = pairs[1][1]
    assert y.shape == (7,)
    assert y.dtype == tf.int32
    consume(y)


f()
