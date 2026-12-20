# Test https://github.com/wala/ML/issues/1535: an element of the array `predict` returns is a row of
# it.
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


consume(Net().predict(np.ones((2, 4), dtype=np.float32))[0])
