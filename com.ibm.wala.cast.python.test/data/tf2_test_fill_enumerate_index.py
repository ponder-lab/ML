import tensorflow as tf


class Item:
    def __init__(self, size):
        self.size = size


def f(a):
    assert a.dtype == tf.int32


def build(items):
    for i, item in enumerate(items):
        filled = tf.fill([item.size], i)
        assert filled.shape == (3,)
        assert filled.dtype == tf.int32
        f(filled)


build([Item(3) for _ in range(2)])
