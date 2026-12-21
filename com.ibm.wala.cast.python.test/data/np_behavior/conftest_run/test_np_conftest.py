# Test https://github.com/wala/ML/issues/1533: a test module that does not enable NumPy behavior runs its tests with it when the `conftest.py` beside it does.
import tensorflow as tf


def test_conftest():
    assert hasattr(tf.ones(()), "astype")
