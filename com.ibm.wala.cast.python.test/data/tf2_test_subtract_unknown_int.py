import numpy as np
import tensorflow as tf


class Monitor:
    def __init__(self, delta=0):
        self.delta = delta
        self.delta *= -1

    def __call__(self, current=None):
        assert current.shape == ()
        assert current.dtype == np.float32
        return current - self.delta


Monitor()(current=np.mean(tf.ones([3])))
