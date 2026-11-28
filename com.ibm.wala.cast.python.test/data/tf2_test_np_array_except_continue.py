# Test: `np.array` of a list whose elements are assigned in a `try` whose bare `except` continues
# the loop. The exception the `except` catches reaches the list's points-to set as a key with no
# allocation site, which the dtype feed of `np.array` threw on, so the analysis of the whole
# program failed (wala/ML#1357).
import numpy as np
import tensorflow as tf


def consume(t):
    return t


class Loader:
    def __init__(self):
        self.samples = ["a", "b"]

    def generate(self):
        x = []
        for sample in self.samples:
            data = np.zeros(10)
            try:
                to_cut = data / (np.abs(data).max() + 1e-6)
            except:
                continue
            x.append(to_cut)
        x = np.array(x, "float32")
        assert x.shape == (2, 10), x.shape
        assert x.dtype == np.float32, x.dtype
        consume(x)
        return x


if __name__ == "__main__":
    Loader().generate()
