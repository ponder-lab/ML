# Test https://github.com/wala/ML/issues/1535: a `Sequential` model's `predict` returns a NumPy array
# of the forward pass's shape and dtype.
import numpy as np
import tensorflow as tf


def consume(x):
    assert isinstance(x, np.ndarray) and x.shape == (2, 3) and x.dtype == np.float32


model = tf.keras.Sequential([tf.keras.layers.Dense(3)])
consume(model.predict(np.ones((2, 4), dtype=np.float32)))
