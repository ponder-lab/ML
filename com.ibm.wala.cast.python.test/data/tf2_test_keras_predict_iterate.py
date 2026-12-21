# Test https://github.com/wala/ML/issues/1535: iterating the array `predict` returns binds its rows.
import numpy as np
import tensorflow as tf


def consume(x):
    assert isinstance(x, np.ndarray) and x.shape == (3,) and x.dtype == np.float32


class Net(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.d = tf.keras.layers.Dense(3)

    def call(self, x):
        return self.d(x)


for row in Net().predict(np.ones((2, 4), dtype=np.float32)):
    consume(row)
