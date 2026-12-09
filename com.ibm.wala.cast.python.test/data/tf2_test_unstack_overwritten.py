# A function given a `tf.unstack` result whose piece the program overwrote reads what it wrote, not the piece (wala/ML#1437).
import tensorflow as tf


def consume(p):
    assert p.shape == (7,) and p.dtype == tf.float32


def first(pieces):
    consume(pieces[0])


pieces = tf.unstack(tf.zeros([2, 3], tf.int32))
pieces[0] = tf.ones([7], tf.float32)
first(pieces)
