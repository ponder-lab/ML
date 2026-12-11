# A display whose elements include a call and a starred choice between tuples keeps each position's elements (wala/ML#989).
import tensorflow as tf


def make(n):
    return tf.ones((n,))


def consume_second(x):
    assert x.dtype == tf.int32


def consume_last(x):
    assert x.shape == (7,)
    assert x.dtype == tf.int64


def build(flag):
    a = (tf.zeros((2,), tf.int32), tf.ones((3,)))
    b = (tf.zeros((4,), tf.int32), tf.ones((6,)))
    t = (make(1), *(a if flag else b), tf.zeros((7,), tf.int64))
    consume_second(t[1])
    consume_last(t[3])


build(True)
build(False)
