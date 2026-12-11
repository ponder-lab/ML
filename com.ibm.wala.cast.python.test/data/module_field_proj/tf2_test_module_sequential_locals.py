# A module-level `Sequential` in a program that reads its namespace by `locals()` at module level (wala/ML#1456).

import tensorflow as tf


def consume(x):
    assert x.shape == (3, 2)
    assert x.dtype == tf.float32


model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(4))
for name in ["model"]:
    locals()[name].add(tf.keras.layers.Dense(2))
consume(model(tf.ones((3, 5))))
