# Test: An augmented store into a slice evaluates a bound that is a call once, as Python does (wala/ML#1130).
import numpy as np

calls = []


def start():
    calls.append(1)
    return 1


def store(z, v):
    z[start() : 3] += v


z = np.ones(4)
store(z, 1.0)
assert list(z) == [1.0, 2.0, 2.0, 1.0] and len(calls) == 1
