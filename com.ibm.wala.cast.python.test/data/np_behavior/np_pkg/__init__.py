# Test https://github.com/wala/ML/issues/1533: a package whose initializer enables NumPy behavior.
from tensorflow.python.ops.numpy_ops import np_config

np_config.enable_numpy_behavior()
