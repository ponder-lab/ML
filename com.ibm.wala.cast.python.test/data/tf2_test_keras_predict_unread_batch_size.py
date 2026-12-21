# Test https://github.com/wala/ML/issues/1535: `predict` given `steps` and a `batch_size` no
# constant holds returns as many rows as those batches hold, a number the call does not show.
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
batch_size = int(os.environ.get("PREDICT_BATCH_SIZE", "10"))
consume(
    model.predict(np.ones((100, 4), dtype=np.float32), batch_size=batch_size, steps=3)
)
