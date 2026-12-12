# Test https://github.com/wala/ML/issues/1472: a Python float the analysis does not fold, on the
# left of a float32 tensor, is converted to the tensor's dtype.
import tensorflow as tf


def consume(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (5, 4)
    assert t.dtype == tf.float32


class Smoothed:

    def __init__(self, rho=1):
        self._rho = rho

    def scale(self, loss):
        return (0.5 / self._rho) * tf.square(loss)


consume(Smoothed().scale(tf.ones([5, 4])))
