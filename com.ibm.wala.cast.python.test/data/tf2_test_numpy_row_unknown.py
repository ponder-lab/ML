# Test, a control: a constant built of values an unmodeled call returns has an unknown shape, since
# each value may be a sequence (wala/ML#1478).
import json

import tensorflow as tf


def consume(t):
    return t


h, w = json.loads("[2, 3]")
scale = tf.constant([h, w, h, w], dtype=tf.float32)
assert scale.shape == (4,)
consume(scale)
