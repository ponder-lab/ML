# Test a class looked up by `get` with a key that is not a constant, then instantiated and called
# through a list: https://github.com/wala/ML/issues/1517.
import tensorflow as tf


class Mask:
    def __init__(self, n=1):
        self.n = n

    def augment(self, x):
        dims = x.shape.as_list()
        assert dims == [2, 3]
        return x


class Shift:
    def __init__(self, k=2):
        self.k = k

    def augment(self, x):
        assert x.shape == (2, 3)
        return x


REGISTRY = {"mask": Mask, "shift": Shift}


def build(config):
    methods = []
    for key, value in config.items():
        cls = REGISTRY.get(key, None)
        if cls is None:
            raise KeyError(key)
        methods.append(cls(**value))
    return methods


def apply(x, methods):
    out = x
    for m in methods:
        out = m.augment(out)
    return out


y = apply(tf.ones([2, 3]), build({"mask": {"n": 2}}))
assert y.shape == (2, 3)
