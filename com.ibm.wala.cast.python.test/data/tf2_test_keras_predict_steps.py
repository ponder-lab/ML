# Test https://github.com/wala/ML/issues/1535: `predict` runs the first `steps` batches of
# `batch_size` rows only, so its array has 30 of the input's 100 rows.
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
consume(model.predict(np.ones((100, 4), dtype=np.float32), batch_size=10, steps=3))
