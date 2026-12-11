# A Python float of unknown value passed to a parameter: a float of a list's length a loop grows (wala/ML#1459).
import numpy as np
import tensorflow as tf


def f(x):
    return x


xs = []
for c in "abc":
    xs.append(c)
f(float(len(xs)))
