# Test https://github.com/wala/ML/issues/1040: a `**` argument may supply a parameter whose default
# is `None`, so a call passing one does not leave the parameter to its default.
import tensorflow as tf


def by_keywords(x, mask=None):
    if mask is None:
        return x
    return x * mask


o1 = by_keywords(tf.ones([2]), tf.ones([2]))
o2 = by_keywords(tf.ones([2]), **{"mask": tf.ones([2])})
assert o1.shape == (2,) and o1.dtype == tf.float32
assert o2.shape == (2,) and o2.dtype == tf.float32
