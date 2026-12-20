# Test https://github.com/wala/ML/issues/1535: `predict` given a number of steps no constant holds
# returns an array of the input's rows or of fewer, a number the call does not show.
import os

import numpy as np
import tensorflow as tf


def consume(x):
    assert isinstance(x, np.ndarray) and x.shape == (30, 3) and x.dtype == np.float32


class Net(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.d = tf.keras.layers.Dense(3)

    def call(self, x):
        return self.d(x)


model = Net()
steps = int(os.environ.get("PREDICT_STEPS", "3"))
consume(model.predict(np.ones((100, 4), dtype=np.float32), batch_size=10, steps=steps))
