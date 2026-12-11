# A module-level `Sequential` another module reads as an attribute of the module and adds to (wala/ML#1456).
import tensorflow as tf

import pkg.seqmod as seqmod


def consume(x):
    assert x.shape == (3, 2)
    assert x.dtype == tf.float32


seqmod.model.add(tf.keras.layers.Dense(2))
consume(seqmod.model(tf.ones((3, 5))))
