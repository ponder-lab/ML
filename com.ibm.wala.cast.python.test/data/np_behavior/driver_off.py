# Test https://github.com/wala/ML/issues/1533: a script that does not enable NumPy behavior runs without it, though another
# script of the project enables it.
import tensorflow as tf


def f_off():
    assert not hasattr(tf.ones(()), "astype")


f_off()
