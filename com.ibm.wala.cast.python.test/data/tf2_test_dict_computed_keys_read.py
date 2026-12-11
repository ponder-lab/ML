# A dictionary built from pairs whose keys are computed at run time, read by a constant key (wala/ML#1431).
import tensorflow as tf


def consume(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float32


def build(names, values):
    table = dict(zip([int(name) for name in names], values))
    consume(table[3])


build(["3"], [tf.ones((2,))])
