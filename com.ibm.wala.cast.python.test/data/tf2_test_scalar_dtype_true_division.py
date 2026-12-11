# The true division of a Python int of unknown value passed to a parameter (wala/ML#1459).
import numpy as np
import tensorflow as tf


def f(x):
    return x


xs = []
for c in "abc":
    xs.append(c)
f(len(xs) / 2)
