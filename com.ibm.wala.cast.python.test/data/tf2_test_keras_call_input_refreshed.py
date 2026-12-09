# Test https://github.com/wala/ML/issues/1428: a fresh list whose first element is a conversion a layer returned, applied in a loop, is copied while the conversion passes as it is.
import numpy as np
import tensorflow as tf


def consume(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (2,)
    assert t.dtype == tf.float32


class Refresh(tf.keras.layers.Layer):

    def call(self, inputs):
        consume(inputs[0] * 2.0)
        return inputs


refreshed = [np.ones([2]), np.ones([2], dtype=np.int64)]
for _ in range(3):
    refreshed = Refresh()([refreshed[0], np.ones([2], dtype=np.int64)])
