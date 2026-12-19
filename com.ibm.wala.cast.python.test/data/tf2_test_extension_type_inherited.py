"""An extension type's generated constructor takes the fields its bases declare before its own (https://github.com/wala/ML/issues/1524)."""

import tensorflow as tf


class Base(tf.experimental.ExtensionType):
    inherited: tf.Tensor


class Derived(Base):
    own: tf.Tensor


def consume_inherited(x):
    assert x.shape == (2,) and x.dtype == tf.float32


def consume_own(x):
    assert x.shape == (3,) and x.dtype == tf.float32


derived = Derived(tf.ones([2]), tf.zeros([3]))
consume_inherited(derived.inherited)
consume_own(derived.own)
