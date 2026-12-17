# Two tensors zipped directly, rather than lists of tensors, and unpacked in a `for` loop: each
# loop variable is a row of its own tensor.
import tensorflow as tf


def consume_first(t):
    pass


def consume_second(t):
    pass


def loop_zip():
    a = tf.ones([3, 5])
    b = tf.zeros([3, 4], tf.int32)
    for p, q in zip(a, b):
        consume_first(p)
        assert p.shape == (5,)
        assert p.dtype == tf.float32
        consume_second(q)
        assert q.shape == (4,)
        assert q.dtype == tf.int32


loop_zip()
