# Test https://github.com/wala/ML/issues/1424: TensorFlow raises on tensor operands of different
# dtypes, so the dtype of an operation between two tensors is one both operands allow, whatever
# their order. `x` is cast to a dtype the analysis does not resolve, so it reads beside an unknown
# dtype.
import sys

import numpy as np
import tensorflow as tf


def consume_left(h):
    assert h.shape == (3, 4)
    assert h.dtype == tf.float32


def consume_right(h):
    assert h.shape == (3, 4)
    assert h.dtype == tf.float32


def consume_activated(h):
    assert h.shape == (3, 4)
    assert h.dtype == tf.float32


def consume_looped(h):
    assert h.shape == (3, 4)
    assert h.dtype == tf.float32


def consume_array_operand(h):
    assert h.shape == (3, 4)
    assert h.dtype == tf.float32


def consume_disjoint(h):
    pass


def consume_scaled_by_own_dtype(h):
    assert h.shape == (2,)
    assert h.dtype == tf.float32


def consume_unknown_times_mixed(h):
    assert h.shape == (3, 4)
    assert h.dtype == tf.float32


def unknown_times_mixed(u, a, b, flag):
    m = a if flag else b
    return u * m


def scaled_by_own_dtype(x):
    return x / tf.constant(10.0, dtype=x.dtype)


def consume_truediv(h):
    assert h.shape == (2,)
    assert h.dtype == tf.float64


def consume_floordiv(h):
    assert h.shape == (2,)
    assert h.dtype == tf.int32


def consume_less(h):
    assert h.shape == (2,)
    assert h.dtype == tf.bool


def consume_joined(h):
    assert h.shape == (1,)
    assert h.dtype == tf.string


def truediv(a, b):
    return a / b


def floordiv(a, b):
    return a // b


def less(a, b):
    return a < b


def joined(a, b):
    return a + b


def left(x, w, y):
    return x * w + y


def right(x, w, y):
    return y + x * w


def activated(x, w, y, activation=None):
    h = x * w + y
    if activation is not None:
        h = activation(h)
    return h


def looped(x, w):
    h = tf.ones([3, 4])
    for _ in range(3):
        h = tf.nn.relu(x * w + h)
    return h


def disjoint(a, b):
    return a + b


def array_operand(x, a):
    return x * a


x = tf.cast(tf.ones([3, 4]), tf.dtypes.as_dtype("float32"))
w = tf.ones([3, 4])
consume_left(left(x, w, tf.ones([3, 4])))
consume_right(right(x, w, tf.ones([3, 4])))
consume_activated(activated(x, w, tf.ones([3, 4]), activation=tf.nn.relu))
consume_looped(looped(x, w))
# An ndarray operand converts as TensorFlow converts it, so it does not decide the dtype.
consume_array_operand(array_operand(x, np.ones((3, 4), dtype=np.float32)))

# An operator's own result rule applies after the operands agree.
consume_truediv(truediv(tf.constant([1, 2]), tf.constant([3, 4])))
consume_floordiv(floordiv(tf.constant([1, 2]), tf.constant([3, 4])))
consume_less(less(tf.constant([1, 2]), tf.constant([3, 4])))
consume_joined(joined(tf.constant(["a"]), tf.constant(["b"])))

# A dtype the analysis does not resolve at all.
unknown = tf.cast(tf.ones([2]), tf.dtypes.as_dtype("float32"))
consume_scaled_by_own_dtype(scaled_by_own_dtype(unknown))

# An operand of unknown dtype alone times one that may be of unknown dtype or float32.
consume_unknown_times_mixed(
    unknown_times_mixed(
        tf.cast(tf.ones([3, 4]), tf.dtypes.as_dtype("float32")),
        tf.cast(tf.ones([3, 4]), tf.dtypes.as_dtype("float32")),
        tf.ones([3, 4]),
        len(sys.argv) > 0,
    )
)

# Disjoint dtypes raise before the consumer runs.
try:
    consume_disjoint(disjoint(tf.ones([2]), tf.ones([2], dtype=tf.float64)))
except tf.errors.InvalidArgumentError:
    pass
