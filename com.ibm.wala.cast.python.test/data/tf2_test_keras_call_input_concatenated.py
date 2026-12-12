# Test https://github.com/wala/ML/issues/1470: a list concatenation passed as a layer's inputs
# reaches `call` as a list of tensors, so `call` unpacks its elements.
import tensorflow as tf


def consume(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (2,)
    assert t.dtype == tf.float32


class Unpacked(tf.keras.layers.Layer):

    def call(self, data):
        a, b = data
        consume(b)
        return a


x = tf.ones([2])
rest = [tf.zeros([2])]
Unpacked()([x] + rest)
