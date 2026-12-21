# Test https://github.com/wala/ML/issues/1533: a value that may be a Keras model's `predict` output
# or another array is an array either way, so its `astype` converts both.
import numpy as np
import tensorflow as tf


def consume(x):
    assert (
        isinstance(x, np.ndarray)
        and x.dtype == np.float64
        and x.shape in ((2, 3), (5, 20))
    )


class Net(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.d = tf.keras.layers.Dense(3)

    def call(self, x):
        return self.d(x)


model = Net()
for predicted in (True, False):
    if predicted:
        x = model.predict(np.ones((2, 4), dtype=np.float32))
    else:
        x = np.ones((5, 20), dtype=np.float32)
    consume(x.astype(np.float64))
