# Test https://github.com/wala/ML/issues/1535: given `steps` but no `batch_size`, `predict` sizes its
# batches from the steps, which then cover every one of the input's 100 rows.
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
consume(model.predict(np.ones((100, 4), dtype=np.float32), steps=2))
