# Stacking a `tf.split` result given a size list counts the list's entries (wala/ML#1439).
import tensorflow as tf


def consume(s):
    assert s.shape == (2, 3, 3) and s.dtype == tf.int32


consume(tf.stack(tf.split(tf.zeros([6, 3], tf.int32), [3, 3])))
