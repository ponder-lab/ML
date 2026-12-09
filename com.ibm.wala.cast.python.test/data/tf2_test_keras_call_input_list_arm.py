# Test https://github.com/wala/ML/issues/1428: the tensor a layer converts its input to is no list,
# so an isinstance test against list rules out the arm that makes an array of one.
import numpy as np
import tensorflow as tf


def consume(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape in ((4,), (2,))
    assert t.dtype == tf.int32


def to_numpy(data):
    if tf.is_tensor(data):
        return data.numpy()
    elif isinstance(data, list):
        return np.array(data)
    return data


class Sampled(tf.keras.layers.Layer):

    def call(self, inputs):
        x, index = inputs
        consume(index)
        return [x, to_numpy(index)[np.array([0, 1])]]


h = np.ones([4, 3], dtype=np.float32)
index = np.zeros([4], dtype=np.int32)
for layer in [Sampled(), Sampled()]:
    h, index = layer([h, index])
