# Test: a comprehension over a list of lists built by `append`, each element concatenated, then
# unpacked. The list holds its elements without positions, so the second element read is computed
# from either list (wala/ML#1486).
import tensorflow as tf


def consume(t):
    pass


def f():
    groups = []
    groups.append([tf.ones((2, 3)), tf.ones((4, 3))])
    groups.append([tf.ones((5, 7)), tf.ones((6, 7))])
    first, second = [tf.concat(list(g), axis=0) for g in groups]
    assert first.shape == (6, 3)
    assert second.shape == (11, 7)
    consume(second)


f()
