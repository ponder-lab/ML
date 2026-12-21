# Test https://github.com/wala/ML/issues/1533: a test module that does not enable NumPy behavior runs
# its tests without it when pytest collects it alone, even beside a script that enables it, since
# the script runs as a process of its own.
import tensorflow as tf


def test_plain():
    assert not hasattr(tf.ones(()), "astype")
