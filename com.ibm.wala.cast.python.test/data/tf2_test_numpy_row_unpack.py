# Test: a height and a width unpacked from a row of the array a tensor's `numpy()` returns are
# scalars, so a constant built of them is a vector of four (wala/ML#1478).
import tensorflow as tf


def consume(t):
    return t


def pad_shapes(meta):
    return tf.cast(meta[..., 6:8], tf.int32).numpy()


shapes = pad_shapes(tf.ones((2, 11)))
for i in range(shapes.shape[0]):
    h, w = shapes[i]
    scale = tf.constant([h, w, h, w], dtype=tf.float32)
    assert scale.shape == (4,)
    consume(scale)
