# Test https://github.com/wala/ML/issues/1428: the tensor a layer converts its input to is dense, so
# an isinstance test against tf.sparse.SparseTensor rules out the sparse arm.
import numpy as np
import tensorflow as tf


def consume(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (4,)
    assert t.dtype == tf.int32


class Sampled(tf.keras.layers.Layer):

    def call(self, inputs):
        if isinstance(inputs, tf.sparse.SparseTensor):
            inputs = tf.sparse.reorder(inputs)
        consume(inputs)
        return inputs


Sampled()(np.zeros([4], dtype=np.int32))
