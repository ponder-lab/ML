# A function given a `tf.unstack` result reads a piece by its index (wala/ML#1437).
import tensorflow as tf


def consume(p):
    assert p.shape == (3,) and p.dtype == tf.int32


def first(pieces):
    consume(pieces[0])


first(tf.unstack(tf.zeros([2, 3], tf.int32)))
