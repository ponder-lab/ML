# Python bools passed to a parameter (wala/ML#1459).
import numpy as np
import tensorflow as tf


def f(x):
    return x


f(True)
f(False)
