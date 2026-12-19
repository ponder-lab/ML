"""An extension type's own constructor runs, and the fields it stores are converted after it (https://github.com/wala/ML/issues/1524)."""

import tensorflow as tf


class Doubled(tf.experimental.ExtensionType):
    values: tf.Tensor

    def __init__(self, value):
        self.values = [value, value]


def consume(x):
    assert x.shape == (2, 3) and x.dtype == tf.float32


doubled = Doubled(tf.ones([3]))
assert isinstance(doubled.values, tf.Tensor)
consume(doubled.values)
