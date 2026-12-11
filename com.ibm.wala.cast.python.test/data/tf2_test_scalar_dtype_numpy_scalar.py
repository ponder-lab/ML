# A NumPy scalar passed to a parameter (wala/ML#1459).
import numpy as np
import tensorflow as tf


def f(x):
    return x


f(np.float64(1.0))
