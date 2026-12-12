# Test https://github.com/wala/ML/issues/1472: a Python int the analysis does not fold, on the left
# of a float32 tensor, is converted to the tensor's dtype.
import tensorflow as tf


def consume(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (2,)
    assert t.dtype == tf.float32


class Repeated:

    def __init__(self, n=3):
        self._n = n

    def scale(self, t):
        return (self._n * 2) * t


consume(Repeated().scale(tf.ones([2])))
