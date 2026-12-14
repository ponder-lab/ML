# Test, a control: the array a tensor's `numpy()` returns indexed by a tuple-valued variable selects
# along several axes, so a constant built of the selection keeps an unknown shape here
# (wala/ML#1478).
import tensorflow as tf


def consume(t):
    return t


def pad_shapes(meta):
    return tf.cast(meta[..., 6:8], tf.int32).numpy()


shapes = pad_shapes(tf.ones((2, 11)))
idx = (0, 1)
v = shapes[idx]
pair = tf.constant([v, v], dtype=tf.float32)
assert pair.shape == (2,)
consume(pair)
