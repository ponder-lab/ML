# Test https://github.com/wala/ML/issues/1535: a Keras model with two outputs returns, from
# `predict`, a tuple of two NumPy arrays, one of each output's shape and dtype, as its `call` does.
import numpy as np
import tensorflow as tf


def consume(x):
    assert (
        isinstance(x, np.ndarray)
        and x.dtype == np.float32
        and x.shape in ((2, 3), (2, 5))
    )


class Net(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.a = tf.keras.layers.Dense(3)
        self.b = tf.keras.layers.Dense(5)

    def call(self, x):
        return self.a(x), self.b(x)


model = Net()
outputs = model.predict(np.ones((2, 4), dtype=np.float32))
assert isinstance(outputs, tuple) and len(outputs) == 2
first, second = outputs
consume(first)
consume(second)
