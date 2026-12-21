# Test https://github.com/wala/ML/issues/1535: a Keras model's `predict` output is a NumPy array, so
# a `tf.is_tensor` test of it never takes its true arm, and `consume` only ever receives `None`.
import numpy as np
import tensorflow as tf


def consume(x):
    assert x is None


class Net(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.d = tf.keras.layers.Dense(3)

    def call(self, x):
        return self.d(x)


model = Net()
preds = model.predict(np.ones((2, 4), dtype=np.float32))
assert isinstance(preds, np.ndarray)

if tf.is_tensor(preds):
    consume(preds)

consume(None)
