# Test https://github.com/wala/ML/issues/1533: pytest collects every test module before it runs a test, so a test of a
# module that does not enable NumPy behavior runs with it when another collected module does. Its
# assertion holds only when pytest collects it with `test_np_on.py`; alone, it fails.
import tensorflow as tf


def test_off():
    assert hasattr(tf.ones(()), "astype")
