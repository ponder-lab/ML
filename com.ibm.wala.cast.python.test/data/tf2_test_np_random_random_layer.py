# Test https://github.com/wala/ML/issues/1561: A Keras layer called on an `np.random.random` array receives a
# `float32` tensor of the array's shape, since the layer casts a floating input to its compute
# dtype.
import numpy as np
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.float32
    assert x.shape == (3, 10, 4)


class Identity(tf.keras.layers.Layer):

    def call(self, inputs):
        consume(inputs)
        return inputs


Identity()(np.random.random([3, 10, 4]))
