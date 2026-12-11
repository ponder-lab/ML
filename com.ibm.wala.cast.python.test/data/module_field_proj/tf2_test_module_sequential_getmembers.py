# A module-level `Sequential` in a program that reads its members through `inspect.getmembers` (wala/ML#1456).
import inspect
import sys

import tensorflow as tf


def consume(x):
    assert x.shape == (3, 2)
    assert x.dtype == tf.float32


def grow(name):
    dict(inspect.getmembers(sys.modules[__name__]))[name].add(tf.keras.layers.Dense(2))


model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(4))
grow("model")
consume(model(tf.ones((3, 5))))
