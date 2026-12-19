"""An extension type's tuple field converts a list to a tuple, so a test for a tuple holds (https://github.com/wala/ML/issues/1524).

The analysis does not read the field's declared type (https://github.com/wala/ML/issues/205), so it must not decide the test false.
"""

import typing

import tensorflow as tf


class Pair(tf.experimental.ExtensionType):
    items: typing.Tuple[tf.Tensor, ...]


def consume(x):
    assert x.shape == (2,) and x.dtype == tf.float32


pair = Pair([tf.ones([2]), tf.zeros([2])])
assert isinstance(pair.items, tuple)
if isinstance(pair.items, tuple):
    consume(pair.items[0])
