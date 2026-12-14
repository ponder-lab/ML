# Test: a comprehension over a list literal of lists, each concatenated, then unpacked. The second
# element is computed from the second list alone (wala/ML#1486).
import tensorflow as tf


def consume(t):
    pass


def f():
    groups = [[tf.ones((2, 3)), tf.ones((4, 3))], [tf.ones((5, 7)), tf.ones((6, 7))]]
    first, second = [tf.concat(list(g), axis=0) for g in groups]
    assert first.shape == (6, 3)
    assert second.shape == (11, 7)
    consume(second)


f()
