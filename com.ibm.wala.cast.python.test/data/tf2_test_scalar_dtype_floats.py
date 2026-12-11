# Python floats passed to a parameter (wala/ML#1459).
import numpy as np
import tensorflow as tf


def f(x):
    return x


f(0.5)
f(2.0)
