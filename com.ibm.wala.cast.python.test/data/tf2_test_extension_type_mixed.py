"""An extension type's fields, passed by position and by keyword, hold their arguments (https://github.com/wala/ML/issues/1524)."""

import tensorflow as tf


class Wrapped(tf.experimental.ExtensionType):
    values: tf.Tensor
    mask: tf.Tensor


def consume(x):
    assert x.shape == (2, 3) and x.dtype == tf.float32


def consume_mask(x):
    assert x.shape == (2, 3) and x.dtype == tf.bool


wrapped = Wrapped(tf.ones([2, 3]), mask=tf.ones([2, 3], tf.bool))
consume(wrapped.values)
consume_mask(wrapped.mask)
