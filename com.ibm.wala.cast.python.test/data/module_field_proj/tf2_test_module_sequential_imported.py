# A module-level `Sequential` another module imports and adds to (wala/ML#1456).
import tensorflow as tf

from pkg.seqmod import model


def consume(x):
    assert x.shape == (3, 2)
    assert x.dtype == tf.float32


model.add(tf.keras.layers.Dense(2))
consume(model(tf.ones((3, 5))))
