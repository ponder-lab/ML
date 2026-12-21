# Test https://github.com/wala/ML/issues/1535: a Keras model that returns a dict returns, from
# `predict`, a dict of NumPy arrays under the same keys.
import numpy as np
import tensorflow as tf


def consume(x):
    assert isinstance(x, np.ndarray) and x.shape == (2, 3) and x.dtype == np.float32


class Net(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.a = tf.keras.layers.Dense(3)
        self.b = tf.keras.layers.Dense(5)

    def call(self, x):
        return {"a": self.a(x), "b": self.b(x)}


model = Net()
outputs = model.predict(np.ones((2, 4), dtype=np.float32))
assert isinstance(outputs, dict) and len(outputs) == 2
consume(outputs["a"])
