import tensorflow as tf


def f(x):
    assert x.shape == (1, 2) and x.dtype == tf.float32


def g(x):
    assert x.shape == (1, 2) and x.dtype == tf.float32


def h(x):
    assert x.shape == (1, 105) and x.dtype == tf.bool


def k(x):
    assert x.shape == (1, 2) and x.dtype == tf.float32


def local_from_import():
    # A function-local import reads the package `utils` first, which `layers/utils.py` does not
    # define.
    from utils.featurizers import make

    f(make())


def local_plain_import():
    import utils.featurizers

    g(utils.featurizers.make())


class Model:
    def __init__(self, classes):
        self.classes = classes

    def pick(self, logits):
        # A comparison against a number read through the import is a tensor of the logits' shape
        # without their last axis.
        h(tf.argmax(logits, -1) != self.classes - 1)


def build():
    from utils.featurizers import Featurizer

    return Model(Featurizer().num_classes)


def regular_package():
    # A regular package beside a nested `layers/regular.py` is still the package.
    from regular.ops import make

    k(make())


local_from_import()
local_plain_import()
build().pick(tf.random.uniform((1, 105, 227)))
regular_package()
