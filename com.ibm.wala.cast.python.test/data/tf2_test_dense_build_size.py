# Test https://github.com/wala/ML/issues/1112: a `Dense` layer whose size a layer's `build` computes
# from its `input_shape`, or from stored attributes, has that size as its last axis.
import tensorflow as tf


class Cross(tf.keras.layers.Layer):
    def build(self, input_shape):
        last_dim = input_shape[-1]
        self._dense = tf.keras.layers.Dense(last_dim)
        self.built = True

    def call(self, x):
        return x * self._dense(x) + x


class Heads(tf.keras.layers.Layer):
    def __init__(self):
        super().__init__()
        self.heads = 2
        self.head_size = 4
        self.size = self.heads * self.head_size
        self.proj = tf.keras.layers.Dense(self.size)

    def call(self, x):
        return self.proj(x)


def consume_cross(x):
    assert x.shape == (2, 13) and x.dtype == tf.float32


def consume_chained(x):
    assert x.shape == (2, 13) and x.dtype == tf.float32


def consume_heads(x):
    assert x.shape == (2, 8) and x.dtype == tf.float32


x0 = tf.ones((2, 13))
x1 = Cross()(x0)
consume_cross(x1)
consume_chained(Cross()(x1))
consume_heads(Heads()(tf.ones((2, 3))))
