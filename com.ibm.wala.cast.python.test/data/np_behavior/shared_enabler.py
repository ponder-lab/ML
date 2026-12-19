# Test https://github.com/wala/ML/issues/1533: a module that enables NumPy behavior when imported.
from tensorflow.python.ops.numpy_ops import np_config

np_config.enable_numpy_behavior()
