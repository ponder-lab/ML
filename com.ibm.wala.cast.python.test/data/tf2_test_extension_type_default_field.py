"""A field an extension type's call omits holds its class default (https://github.com/wala/ML/issues/1524)."""

import tensorflow as tf


class Sized(tf.experimental.ExtensionType):
    values: tf.Tensor
    size: int = 3


def consume(x):
    assert x.shape == (3, 2) and x.dtype == tf.float32


sized = Sized(tf.ones([2]))
assert sized.size == 3
consume(tf.ones([sized.size, 2]))
