# Test, a control: a row of the array a tensor's `numpy()` returns indexed by `None` gains an axis
# rather than selecting an element, so a constant built of it keeps an unknown shape here
# (wala/ML#1478).
import tensorflow as tf


def consume(t):
    return t


def pad_shapes(meta):
    return tf.cast(meta[..., 6:8], tf.int32).numpy()


shapes = pad_shapes(tf.ones((2, 11)))
for i in range(shapes.shape[0]):
    v = shapes[i][None]
    stacked = tf.constant([v, v], dtype=tf.float32)
    assert stacked.shape == (2, 1, 2)
    consume(stacked)
