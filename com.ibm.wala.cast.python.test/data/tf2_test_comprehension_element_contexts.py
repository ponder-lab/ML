# Test: an element of a comprehension's list, read at a constant index in a function called with two
# lists. The comprehension's body reads its loop variable through `tf.identity`, so the read keeps
# what each call's list holds rather than re-deriving its position, and the two calls stay apart
# (wala/ML#1486).
import tensorflow as tf


def consume_first(t):
    pass


def consume_second(t):
    pass


def g(ss):
    elements = [tf.identity(c) for c in ss]
    return elements[1]


def f():
    first = g([tf.zeros((2,)), tf.zeros((3,))])
    assert first.shape == (3,)
    consume_first(first)
    second = g([tf.zeros((5,)), tf.zeros((6,))])
    assert second.shape == (6,)
    consume_second(second)


f()
