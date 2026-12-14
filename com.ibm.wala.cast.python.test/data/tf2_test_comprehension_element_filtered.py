# Test: a comprehension with a filter over a list literal of lists, each concatenated, then
# unpacked. A filter may drop an element, so the second element read is computed from any list
# (wala/ML#1486).
import tensorflow as tf


def consume(t):
    pass


def f():
    groups = [[tf.ones((2, 3)), tf.ones((4, 3))], [tf.ones((5, 7)), tf.ones((6, 7))]]
    first, second = [tf.concat(list(g), axis=0) for g in groups if g is not None]
    assert first.shape == (6, 3)
    assert second.shape == (11, 7)
    consume(second)


f()
