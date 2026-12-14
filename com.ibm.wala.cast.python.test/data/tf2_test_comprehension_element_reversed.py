# Test: a comprehension over a list literal of lists that the program reverses first, each element
# concatenated, then unpacked. The list's positions move, so the second element read is computed
# from either list (wala/ML#1486).
import tensorflow as tf


def consume(t):
    pass


def f():
    groups = [[tf.ones((2, 3)), tf.ones((4, 3))], [tf.ones((5, 7)), tf.ones((6, 7))]]
    groups.reverse()
    first, second = [tf.concat(list(g), axis=0) for g in groups]
    assert first.shape == (11, 7)
    assert second.shape == (6, 3)
    consume(second)


f()
