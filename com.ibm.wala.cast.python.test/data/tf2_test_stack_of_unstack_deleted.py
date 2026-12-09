# A `tf.unstack` result the program deletes an entry from has one entry fewer than the call's pieces, so a stack of it counts neither (wala/ML#1439).
import tensorflow as tf


def consume(s):
    assert s.shape == (4, 3) and s.dtype == tf.int32


pieces = tf.unstack(tf.zeros((5, 3), tf.int32))
del pieces[0]
consume(tf.stack(pieces))
