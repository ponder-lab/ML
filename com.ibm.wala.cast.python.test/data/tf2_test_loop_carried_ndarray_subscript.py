# Test https://github.com/wala/ML/issues/1414: a NumPy subscript of `np.array(v)` that a loop
# assigns back to `v` has the array's dtype, as the same statement outside a loop has.
import numpy as np
import tensorflow as tf


def consume_looped(x):
    assert x.shape == (2,)
    assert x.dtype == np.int32


def consume_looped_from_tensor(x):
    assert x.shape == (2,)
    assert x.dtype == np.int32


def consume_once(x):
    assert x.shape == (2,)
    assert x.dtype == np.int32


def looped():
    v = np.array([0, 0, 1], dtype=np.int32)
    for _ in range(2):
        v = np.array(v)[np.array([0, 1])]
        consume_looped(v)


def looped_from_tensor():
    v = tf.constant([0, 0, 1], dtype=tf.int32)
    for _ in range(2):
        v = np.array(v)[np.array([0, 1])]
        consume_looped_from_tensor(v)


def once():
    v = np.array([0, 0, 1], dtype=np.int32)
    v = np.array(v)[np.array([0, 1])]
    consume_once(v)


def consume_sampled(x):
    assert x.shape == (2,)
    assert x.dtype == tf.int32


def convert_union_to_numpy(data):
    if tf.is_tensor(data):
        np_data = data.numpy()
    elif isinstance(data, list):
        np_data = np.array(data)
    else:
        np_data = data
    return np_data


def sample(data, idx):
    # A sampling helper that converts a value that is no tensor to an array before subscripting it.
    if tf.is_tensor(data):
        data = tf.gather(data, idx)
    else:
        data = convert_union_to_numpy(data)
        data = data[idx]
    return data


def sampled():
    v = tf.constant([0, 0, 1], dtype=tf.int32)
    for _ in range(2):
        v = sample(v, tf.constant([0, 1]))
        consume_sampled(v)


looped()
looped_from_tensor()
once()
sampled()
