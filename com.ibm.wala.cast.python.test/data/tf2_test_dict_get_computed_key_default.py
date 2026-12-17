# Test the default of a `get` whose key is not a constant: https://github.com/wala/ML/issues/1517.
import tensorflow as tf


class Mask:
    def augment(self, x):
        assert x.shape == (2, 3)
        return x


class Identity:
    def augment(self, x):
        assert x.shape == (2, 3)
        return x


REGISTRY = {"mask": Mask}

for name in ["identity"]:
    cls = REGISTRY.get(name, Identity)
    y = cls().augment(tf.ones([2, 3]))
    assert y.shape == (2, 3)
