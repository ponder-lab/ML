"""An extension type's field that is no tensor's keeps its argument, so a size it holds shapes a tensor (https://github.com/wala/ML/issues/1524)."""

import tensorflow as tf


class Sized(tf.experimental.ExtensionType):
    size: int


def consume(x):
    assert x.shape == (3, 2) and x.dtype == tf.float32


sized = Sized(3)
assert isinstance(sized.size, int)
consume(tf.ones([sized.size, 2]))
