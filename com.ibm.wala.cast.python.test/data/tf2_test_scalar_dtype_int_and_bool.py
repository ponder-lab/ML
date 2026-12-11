# A Python int or a bool, by a condition, passed to a parameter at one call (wala/ML#1459).
import sys

import numpy as np
import tensorflow as tf


def f(x):
    return x


f(1 if len(sys.argv) > 5 else True)
