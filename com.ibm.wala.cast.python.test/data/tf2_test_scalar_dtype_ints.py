# Python ints that fit in int32 passed to a parameter (wala/ML#1459).
import numpy as np
import tensorflow as tf


def f(x):
    return x


f(1)
f(2)
f(10)
