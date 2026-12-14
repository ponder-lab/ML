# Test: a comprehension's list of concatenations that the program passes on before reading its
# second element. A list passed on may be changed where its positions move, so the element read is
# computed from either list (wala/ML#1486).
import tensorflow as tf


def consume(t):
    pass


def keep(xs):
    return len(xs)


def f():
    groups = [[tf.ones((2, 3)), tf.ones((4, 3))], [tf.ones((5, 7)), tf.ones((6, 7))]]
    elements = [tf.concat(list(g), axis=0) for g in groups]
    keep(elements)
    second = elements[1]
    assert second.shape == (11, 7)
    consume(second)


f()
