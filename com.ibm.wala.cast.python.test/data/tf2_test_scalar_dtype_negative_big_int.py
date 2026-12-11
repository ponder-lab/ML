# A negative Python int too large for int32 passed to a parameter (wala/ML#1459).
import numpy as np
import tensorflow as tf


def f(x):
    return x


f(-2147483649)
