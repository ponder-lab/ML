# A module-level `Sequential` in a program that reads its namespace by `globals()` (wala/ML#1456).
import tensorflow as tf


def consume(x):
    assert x.shape == (3, 2)
    assert x.dtype == tf.float32


def grow(name):
    globals()[name].add(tf.keras.layers.Dense(2))


model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(4))
grow("model")
consume(model(tf.ones((3, 5))))
