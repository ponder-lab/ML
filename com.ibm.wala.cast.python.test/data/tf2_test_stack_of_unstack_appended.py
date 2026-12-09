# A `tf.unstack` result the program appends to has one more entry than the call's pieces, so a stack of it counts neither (wala/ML#1439).
import tensorflow as tf


def consume(s):
    assert s.shape == (5, 3) and s.dtype == tf.int32


pieces = tf.unstack(tf.zeros([4, 3], tf.int32))
pieces.append(tf.ones([3], tf.int32))
consume(tf.stack(pieces))
