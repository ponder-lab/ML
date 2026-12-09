# Stacking a `tf.unstack` result counts its pieces, the unstacked extent (wala/ML#1439).
import tensorflow as tf


def consume(s):
    assert s.shape == (2, 3) and s.dtype == tf.int32


consume(tf.stack(tf.unstack(tf.zeros([2, 3], tf.int32))))
