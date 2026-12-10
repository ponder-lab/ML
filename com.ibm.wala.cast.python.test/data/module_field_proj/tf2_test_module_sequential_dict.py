# A module-level `Sequential` another module grows through the module's `__dict__` (wala/ML#1456).
import tensorflow as tf

from pkg.grower import grow_by_dict


def consume(x):
    assert x.shape == (3, 2)
    assert x.dtype == tf.float32


model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(4))
grow_by_dict(__name__, "model")
consume(model(tf.ones((3, 5))))
