# Stacking a `tf.unstack` result along another axis counts the extent of that axis (wala/ML#1439).
import tensorflow as tf


def consume(s):
    assert s.shape == (4, 2) and s.dtype == tf.int32


consume(tf.stack(tf.unstack(tf.zeros([2, 4], tf.int32), axis=1)))
