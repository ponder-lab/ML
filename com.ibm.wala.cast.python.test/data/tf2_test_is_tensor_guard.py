# Test https://github.com/wala/ML/issues/1415: a `tf.is_tensor(x)` test reads the objects `x` may
# be, so the arm a value cannot take adds nothing. Each helper returns a `(2)` tensor from its
# tensor arm and a `(5)` tensor from its other arm.
import numpy as np
import tensorflow as tf


def consume_tensor(r):
    assert r.shape == (2,)


def consume_numpy(r):
    assert r.shape == (5,)


def consume_either(r):
    assert r.shape in ((2,), (5,))


def consume_bound(r):
    assert r.shape == (2,)


def consume_lstm_state(r):
    assert r.shape == (5,)


def consume_parsed(r):
    assert r.shape == (2,)


def consume_looped(r):
    assert r.shape == (2,)


def which_tensor(x):
    if tf.is_tensor(x):
        r = tf.zeros([2])
    else:
        r = tf.zeros([5])
    return r


def which_numpy(x):
    if tf.is_tensor(x):
        r = tf.zeros([2])
    else:
        r = tf.zeros([5])
    return r


def which_either(x):
    if tf.is_tensor(x):
        r = tf.zeros([2])
    else:
        r = tf.zeros([5])
    return r


def which_bound(x):
    x_is_tensor = tf.is_tensor(x)
    if x_is_tensor:
        r = tf.zeros([2])
    else:
        r = tf.zeros([5])
    return r


def which_lstm_state(x):
    if tf.is_tensor(x):
        r = tf.zeros([2])
    else:
        r = tf.zeros([5])
    return r


def which_parsed(x):
    if tf.is_tensor(x):
        r = tf.zeros([2])
    else:
        r = tf.zeros([5])
    return r


def which_looped(x):
    if tf.is_tensor(x):
        r = tf.zeros([2])
    else:
        r = tf.zeros([5])
    return r


def either(flag):
    if flag:
        return tf.ones([2])
    return [1, 2]


consume_tensor(which_tensor(tf.ones([2])))
consume_numpy(which_numpy(np.ones([2])))
consume_either(which_either(either(True)))
consume_either(which_either(either(False)))
consume_bound(which_bound(tf.ones([2])))

# An LSTM that returns its states returns a list, no tensor.
lstm = tf.keras.layers.LSTM(4, return_state=True)
consume_lstm_state(which_lstm_state(lstm(tf.ones([1, 3, 2]))))

# A parsed sparse feature is a tensor.
example = tf.train.Example(
    features=tf.train.Features(
        feature={"f": tf.train.Feature(int64_list=tf.train.Int64List(value=[1, 2]))}
    )
)
spec = {"f": tf.io.VarLenFeature(tf.int64)}
parsed = tf.io.parse_single_example(example.SerializeToString(), spec)
consume_parsed(which_parsed(parsed["f"]))

looped = tf.ones([2])
for _ in range(2):
    looped = which_looped(looped)
    consume_looped(looped)
