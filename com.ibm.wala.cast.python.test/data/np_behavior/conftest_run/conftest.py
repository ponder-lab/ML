# Test https://github.com/wala/ML/issues/1533: a `conftest.py` that enables NumPy behavior, which pytest imports before it collects the test modules beside it.
from tensorflow.python.ops.numpy_ops import np_config

np_config.enable_numpy_behavior()
