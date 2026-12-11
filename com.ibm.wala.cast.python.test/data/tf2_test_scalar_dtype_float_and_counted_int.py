# A Python float or an int of unknown value, by a condition, passed to a parameter at one call (wala/ML#1459).
import sys

import numpy as np
import tensorflow as tf


def f(x):
    return x


xs = []
for c in "abc":
    xs.append(c)
f(1.5 if len(sys.argv) > 5 else len(xs))
