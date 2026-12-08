# Test https://github.com/wala/ML/issues/1428: Keras converts the NumPy arrays in a layer
# application's first argument to tensors before `call` runs.

import numpy as np
import tensorflow as tf


def consume_array(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (2,)
    assert t.dtype == tf.float32


def consume_input(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (2,)
    assert t.dtype == tf.float32


def consume_listed(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (2,)
    assert t.dtype == tf.float32


def consume_nested(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (2,)
    assert t.dtype == tf.float32


def consume_integer(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (2,)
    assert t.dtype == tf.int64


def consume_other(t):
    assert isinstance(t, np.ndarray)
    assert t.shape == (2,)
    assert t.dtype == np.float64


def consume_variable(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (2,)
    assert t.dtype == tf.float64


def consume_module(t):
    assert isinstance(t, np.ndarray)
    assert t.shape == (2,)
    assert t.dtype == np.float64


def consume_direct(t):
    assert isinstance(t, np.ndarray)
    assert t.shape == (2,)
    assert t.dtype == np.float64


def consume_keyword(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (2,)
    assert t.dtype == tf.float32


def consume_later_inputs(t):
    assert isinstance(t, np.ndarray)
    assert t.shape == (2,)
    assert t.dtype == np.float64


def consume_relayed(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (2,)
    assert t.dtype == tf.float32


def consume_refreshed(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (2,)
    assert t.dtype == tf.float32


class Array(tf.keras.layers.Layer):

    def call(self, inputs):
        consume_input(inputs)
        consume_array(inputs * 2.0)
        return inputs


class Listed(tf.keras.layers.Layer):

    def call(self, inputs):
        x, e = inputs
        consume_listed(x * 2.0)
        return x


class Nested(tf.keras.layers.Layer):

    def call(self, inputs):
        consume_nested(inputs[1]["k"] * 2.0)
        return inputs


class Integer(tf.keras.layers.Layer):

    def call(self, inputs):
        consume_integer(inputs + 1)
        return inputs


class Other(tf.keras.layers.Layer):

    def call(self, inputs, other):
        consume_other(other * 2.0)
        return inputs


class Held(tf.keras.layers.Layer):

    def call(self, inputs):
        consume_variable(inputs * 2.0)
        return inputs


class Plain(tf.Module):

    def __call__(self, x):
        consume_module(x * 2.0)
        return x


class Direct(tf.keras.layers.Layer):

    def call(self, inputs):
        consume_direct(inputs * 2.0)
        return inputs


class Keyword(tf.keras.layers.Layer):

    def call(self, inputs):
        consume_keyword(inputs * 2.0)
        return inputs


class LaterInputs(tf.keras.layers.Layer):

    def call(self, x, inputs=None):
        consume_later_inputs(inputs * 2.0)
        return x


class Relay(tf.keras.layers.Layer):

    def call(self, inputs):
        consume_relayed(inputs[0] * 2.0)
        return inputs


class Refresh(tf.keras.layers.Layer):

    def call(self, inputs):
        consume_refreshed(inputs[0] * 2.0)
        return inputs


a = np.ones([2])
Array()(a)
Listed()([a, np.array([[0, 1]])])
Nested()([a, {"k": a}])
Integer()(np.ones([2], dtype=np.int64))
Other()(a, np.ones([2]))
Held()(tf.Variable(tf.ones([2], dtype=tf.float64)))
Plain()(a)
Direct().call(a)
Keyword()(inputs=a)
LaterInputs()(a, inputs=np.ones([2]))
relayed = [a, np.ones([2], dtype=np.int64)]
for _ in range(3):
    relayed = Relay()(relayed)
refreshed = [a, np.ones([2], dtype=np.int64)]
for _ in range(3):
    refreshed = Refresh()([refreshed[0], np.ones([2], dtype=np.int64)])
