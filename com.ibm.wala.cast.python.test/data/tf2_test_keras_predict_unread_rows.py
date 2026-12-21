# Test https://github.com/wala/ML/issues/1535: `predict` given an array of rows no constant holds
# returns an array of as many rows, a number the call does not show.
import os

import numpy as np
import tensorflow as tf


def consume(x):
    assert isinstance(x, np.ndarray) and x.shape == (100, 3) and x.dtype == np.float32


class Net(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.d = tf.keras.layers.Dense(3)

    def call(self, x):
        return self.d(x)


model = Net()
rows = int(os.environ.get("PREDICT_ROWS", "100"))
consume(model.predict(np.ones((rows, 4), dtype=np.float32)))
