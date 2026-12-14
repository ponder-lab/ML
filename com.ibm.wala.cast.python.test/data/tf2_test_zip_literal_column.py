# Test: a field of a tuple subscripted off `list(zip(xs, ys))`, where `xs` and `ys` are list
# literals. The tuple at position 1 holds the elements at position 1 (wala/ML#1486).
import tensorflow as tf


def consume(t):
    pass


def f():
    xs = [tf.ones((2, 3)), tf.ones((4, 5))]
    ys = [tf.zeros((6,), tf.int32), tf.zeros((7,), tf.int32)]
    pairs = list(zip(xs, ys))
    x = pairs[1][0]
    assert x.shape == (4, 5)
    assert x.dtype == tf.float32
    consume(x)


f()
