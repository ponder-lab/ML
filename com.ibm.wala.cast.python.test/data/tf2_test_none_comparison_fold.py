# Test https://github.com/wala/ML/issues/1416: a comparison with `None` folds when the other
# side's points-to set is the `None` constant alone, and a branch reads `None` as false.
import numpy as np
import tensorflow as tf


def consume_default(x):
    assert x.shape == (2,)
    assert x.dtype == np.int32


def consume_passed(x):
    assert x.shape == (2,)
    assert x.dtype == np.int64


def consume_truth(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float32


def consume_is_none(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float64


def consume_equals_zero(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float32


def consume_equals_string(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float32


def convert(data, dtype=None):
    np_data = data
    if dtype is not None:
        np_data = np_data.astype(dtype)
    return np_data


def convert_passed(data, dtype=None):
    np_data = data
    if dtype is not None:
        np_data = np_data.astype(dtype)
    return np_data


def cast_on_flag(x, flag=None):
    if flag:
        x = tf.cast(x, tf.float64)
    return x


def cast_on_none(x, dtype=None):
    if dtype is None:
        x = tf.cast(x, tf.float64)
    return x


def cast_on_zero(x, v=None):
    if v == 0:
        x = tf.cast(x, tf.float64)
    return x


def cast_on_mode(x, mode=None):
    if mode == "train":
        x = tf.cast(x, tf.float64)
    return x


consume_default(convert(np.array([1, 2], dtype=np.int32)))
consume_passed(convert_passed(np.array([1, 2], dtype=np.int32), np.int64))
consume_truth(cast_on_flag(tf.ones([2])))
consume_is_none(cast_on_none(tf.ones([2])))
consume_equals_zero(cast_on_zero(tf.ones([2])))
consume_equals_string(cast_on_mode(tf.ones([2])))
