"""An extension type's tensor field converts a nested list to a tensor (https://github.com/wala/ML/issues/1524)."""

import tensorflow as tf


class Wrapped(tf.experimental.ExtensionType):
    values: tf.Tensor


def consume(x):
    assert x.shape == (2, 3) and x.dtype == tf.float32


wrapped = Wrapped([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
assert isinstance(wrapped.values, tf.Tensor)
consume(wrapped.values)
