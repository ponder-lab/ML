# Test: boxes divided by a constant of a height and a width unpacked from a row of the array a
# tensor's `numpy()` returns keep their rank (wala/ML#1478).
import tensorflow as tf


def consume(t):
    return t


def pad_shapes(meta):
    return tf.cast(meta[..., 6:8], tf.int32).numpy()


boxes = tf.ones((3, 4))
shapes = pad_shapes(tf.ones((2, 11)))
for i in range(shapes.shape[0]):
    h, w = shapes[i]
    scaled = boxes / tf.constant([h, w, h, w], dtype=tf.float32)
    assert scaled.shape == (3, 4)
    consume(scaled)
