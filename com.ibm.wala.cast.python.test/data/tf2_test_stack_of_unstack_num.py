# Stacking a `tf.unstack` result with an explicit `num` counts `num` pieces where the unstacked extent is unknown (wala/ML#1439).
import tensorflow as tf


def consume(s):
    assert s.shape == (4, 5) and s.dtype == tf.int32


consume(
    tf.stack(
        tf.unstack(
            tf.boolean_mask(tf.zeros([4, 5], tf.int32), tf.ones([4], tf.bool)), num=4
        )
    )
)
