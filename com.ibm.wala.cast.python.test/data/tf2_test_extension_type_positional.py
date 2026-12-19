"""An extension type's field, passed by position, holds its argument (https://github.com/wala/ML/issues/1524)."""

import tensorflow as tf


class Wrapped(tf.experimental.ExtensionType):
    # An attribute the class assigns without an annotation is no field.
    __name__ = "Wrapped"
    values: tf.Tensor
    scale: int

    def scaled(self):
        return self.values * self.scale


def consume(x):
    assert x.shape == (2, 3) and x.dtype == tf.float32


wrapped = Wrapped(tf.ones([2, 3]), 2)
assert wrapped.scale == 2
consume(wrapped.values)
