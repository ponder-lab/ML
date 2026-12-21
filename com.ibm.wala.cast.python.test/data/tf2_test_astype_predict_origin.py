# Test https://github.com/wala/ML/issues/1533: without NumPy behavior, a Keras model's `predict`
# returns a NumPy array, so its `astype` result is an array.
import numpy as np
import tensorflow as tf


def consume(x):
    assert isinstance(x, np.ndarray) and x.shape == (2, 3) and x.dtype == np.float64


class Net(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.d = tf.keras.layers.Dense(3)

    def call(self, x):
        return self.d(x)


model = Net()
preds = model.predict(np.ones((2, 4), dtype=np.float32))
consume(preds.astype(np.float64))
