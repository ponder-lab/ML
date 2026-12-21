# Test https://github.com/wala/ML/issues/1533: a helper's `astype` converts a Keras model's
# `predict` output, a NumPy array, as it converts any other array.
import numpy as np
import tensorflow as tf


def consume(x):
    assert (
        isinstance(x, np.ndarray)
        and x.dtype == np.float64
        and x.shape in ((2, 3), (5, 20))
    )


def to_float64(x):
    return x.astype(np.float64)


class Net(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.d = tf.keras.layers.Dense(3)

    def call(self, x):
        return self.d(x)


model = Net()
consume(to_float64(model.predict(np.ones((2, 4), dtype=np.float32))))
consume(to_float64(np.ones((5, 20), dtype=np.float32)))
