# Test https://github.com/wala/ML/issues/1535: a functional model built with a list of outputs
# returns, from `predict`, a list of arrays, so an element is the array of the output at that
# position.
import numpy as np
import tensorflow as tf


def consume(x):
    assert isinstance(x, np.ndarray) and x.shape == (2, 3, 5) and x.dtype == np.float32


inputs = tf.keras.layers.Input([3, 4])
model = tf.keras.Model(
    inputs, [tf.keras.layers.Dense(5)(inputs), tf.keras.layers.Dense(5)(inputs)]
)
consume(model.predict(np.ones((2, 3, 4), dtype=np.float32))[0])
