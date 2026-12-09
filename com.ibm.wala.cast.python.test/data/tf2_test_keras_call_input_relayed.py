# Test https://github.com/wala/ML/issues/1428: a list a layer returns, which a loop applies the layer to again, is converted once.
import numpy as np
import tensorflow as tf


def consume(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (2,)
    assert t.dtype == tf.float32


class Relay(tf.keras.layers.Layer):

    def call(self, inputs):
        consume(inputs[0] * 2.0)
        return inputs


relayed = [np.ones([2]), np.ones([2], dtype=np.int64)]
for _ in range(3):
    relayed = Relay()(relayed)
