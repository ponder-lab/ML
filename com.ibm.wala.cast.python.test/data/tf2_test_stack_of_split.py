# Stacking a `tf.split` result counts its splits (wala/ML#1439).
import tensorflow as tf


def consume(s):
    assert s.shape == (2, 2, 3) and s.dtype == tf.int32


consume(tf.stack(tf.split(tf.zeros([4, 3], tf.int32), 2)))
