# Test: a field of a tuple subscripted off `list(zip(xs, ys))` at a position past the ones the
# summary of `zip` holds one by one, which reads the elements at every position (wala/ML#1486).
import tensorflow as tf


def consume(t):
    pass


def f():
    xs = [tf.ones((1,)), tf.ones((2,)), tf.ones((3,)), tf.ones((4,)), tf.ones((5,))]
    ys = [tf.ones((1,)), tf.ones((2,)), tf.ones((3,)), tf.ones((4,)), tf.ones((5,))]
    pairs = list(zip(xs, ys))
    x = pairs[4][0]
    assert x.shape == (5,)
    consume(x)


f()
