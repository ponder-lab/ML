# Test https://github.com/wala/ML/issues/1535: an element of what `predict` returns for a functional
# model built with a list of outputs has `predict`'s rows, the first `steps` batches of
# `batch_size`.
import numpy as np
import tensorflow as tf


def consume(x):
    assert isinstance(x, np.ndarray) and x.shape == (30, 3, 5) and x.dtype == np.float32


inputs = tf.keras.layers.Input([3, 4])
model = tf.keras.Model(
    inputs, [tf.keras.layers.Dense(5)(inputs), tf.keras.layers.Dense(5)(inputs)]
)
consume(
    model.predict(np.ones((100, 3, 4), dtype=np.float32), batch_size=10, steps=3)[0]
)
