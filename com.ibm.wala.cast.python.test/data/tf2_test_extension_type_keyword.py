"""An extension type's field, passed by keyword, holds its argument (https://github.com/wala/ML/issues/1524)."""

import tensorflow as tf


class Wrapped(tf.experimental.ExtensionType):
    values: tf.Tensor
    scale: int


def consume(x):
    assert x.shape == (2, 3) and x.dtype == tf.float32


wrapped = Wrapped(scale=2, values=tf.ones([2, 3]))
consume(wrapped.values)
