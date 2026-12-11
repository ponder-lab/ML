# A dictionary stored into under a key computed at run time, copied, and read by a constant key (wala/ML#1431).
import tensorflow as tf


def consume(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float32


def build(name, value):
    table = {}
    table[int(name)] = value
    consume(dict(table)[3])


build("3", tf.ones((2,)))
