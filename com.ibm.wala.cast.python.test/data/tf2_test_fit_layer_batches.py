# Test https://github.com/wala/ML/issues/1367: inside a subclassed model's `call`, an operation on
# the batch `fit` cuts from an array has the batch's first dimension, not the whole array's.
import numpy as np
import tensorflow as tf


def consume_inputs(x):
    assert x.shape == (100, 784) and x.dtype == tf.float32


def consume_matmul(x):
    assert x.shape == (100, 8) and x.dtype == tf.float32


def consume_mul(x):
    assert x.shape == (100, 784) and x.dtype == tf.float32


def consume_reshape(x):
    assert x.shape == (100, 28, 28) and x.dtype == tf.float32


def consume_flatten(x):
    assert x.shape == (100, 784) and x.dtype == tf.float32


def consume_dense(x):
    assert x.shape == (100, 32) and x.dtype == tf.float32


def consume_inner(x):
    assert x.shape == (100, 32) and x.dtype == tf.float32


def consume_conv(x):
    assert x.shape == (100, 28, 28, 4) and x.dtype == tf.float32


def consume_first(x):
    assert x.shape == (100, 784) and x.dtype == tf.float32


def consume_second(x):
    assert x.shape == (100, 16) and x.dtype == tf.float32


def consume_row(x):
    assert x.shape == (784,) and x.dtype == tf.float32


def consume_direct(x):
    assert x.shape == (10, 32) and x.dtype == tf.float32


def consume_batched_dataset(x):
    assert x.shape[1:] == (32,) and x.dtype == tf.float32


class Inner(tf.keras.layers.Layer):
    def call(self, inputs):
        consume_inner(inputs)
        return inputs


class Ops(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.d0 = tf.keras.layers.Dense(32)
        self.flat = tf.keras.layers.Flatten()
        self.inner = Inner()
        self.w = tf.ones((784, 8))

    def call(self, inputs):
        consume_inputs(inputs)
        consume_row(inputs[0])
        consume_matmul(tf.matmul(inputs, self.w))
        consume_mul(inputs * 2.0)
        consume_reshape(tf.reshape(inputs, [-1, 28, 28]))
        consume_flatten(self.flat(inputs))
        d = self.d0(inputs)
        consume_dense(d)
        return self.inner(d)


class Conv(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.conv = tf.keras.layers.Conv2D(4, (3, 3), padding="SAME")

    def call(self, inputs):
        y = self.conv(inputs)
        consume_conv(y)
        return tf.reduce_sum(y, axis=[1, 2, 3])


class TwoInputs(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.da = tf.keras.layers.Dense(4)
        self.db = tf.keras.layers.Dense(4)

    def call(self, inputs):
        a, b = inputs
        consume_first(a)
        consume_second(b)
        return self.da(a) + self.db(b)


class Direct(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.d0 = tf.keras.layers.Dense(32)

    def call(self, inputs):
        d = self.d0(inputs)
        consume_direct(d)
        return d


class BatchedDataset(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.d0 = tf.keras.layers.Dense(32)

    def call(self, inputs):
        d = self.d0(inputs)
        consume_batched_dataset(d)
        return d


ops = Ops()
ops.compile(optimizer="sgd", loss="mse")
ops.fit(
    np.zeros((600, 784), dtype=np.float32),
    np.zeros((600, 32), dtype=np.float32),
    batch_size=100,
    epochs=1,
    verbose=0,
)

conv = Conv()
conv.compile(optimizer="sgd", loss="mse")
conv.fit(
    np.zeros((600, 28, 28, 1), dtype=np.float32),
    np.zeros((600,), dtype=np.float32),
    batch_size=100,
    epochs=1,
    verbose=0,
)

two_inputs = TwoInputs()
two_inputs.compile(optimizer="sgd", loss="mse")
two_inputs.fit(
    (np.zeros((600, 784), dtype=np.float32), np.zeros((600, 16), dtype=np.float32)),
    np.zeros((600, 4), dtype=np.float32),
    batch_size=100,
    epochs=1,
    verbose=0,
)

Direct()(tf.zeros((10, 784)))

batched_dataset = BatchedDataset()
batched_dataset.compile(optimizer="sgd", loss="mse")
batched_dataset.fit(
    tf.data.Dataset.from_tensor_slices(
        (tf.zeros((600, 784)), tf.zeros((600, 32)))
    ).batch(100),
    epochs=1,
    verbose=0,
)
