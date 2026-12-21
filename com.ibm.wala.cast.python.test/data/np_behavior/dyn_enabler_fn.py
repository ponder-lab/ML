# Test https://github.com/wala/ML/issues/1533: a module whose function enables NumPy behavior, which
# no code the analysis resolves calls.
from tensorflow.python.ops.numpy_ops import np_config


def turn_on():
    np_config.enable_numpy_behavior()
