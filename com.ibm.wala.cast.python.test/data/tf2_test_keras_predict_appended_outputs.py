# Test https://github.com/wala/ML/issues/1535: a functional model built with a list of outputs it
# appends returns, from `predict`, a list of `float32` arrays, which keep their dtype through a
# reshape and a concatenation.
import numpy as np
import tensorflow as tf


def consume(x):
    assert x.shape == (12, 5) and x.dtype == tf.float32


def head(features):
    raw = tf.keras.layers.Dense(5)(features)
    return tf.concat([tf.sigmoid(raw[..., :2]), tf.exp(raw[..., 2:])], axis=-1)


inputs = tf.keras.layers.Input([3, 4])
outputs = []
for i in range(2):
    outputs.append(head(inputs))

model = tf.keras.Model(inputs, outputs)
pred = model.predict(np.ones((2, 3, 4), dtype=np.float32))
pred = [tf.reshape(x, (-1, tf.shape(x)[-1])) for x in pred]
consume(tf.concat(pred, axis=0))
