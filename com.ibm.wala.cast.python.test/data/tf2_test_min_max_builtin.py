import tensorflow as tf

# wala/ML#1129: Python's builtin `max` returns one of its positional arguments when given several,
# and iterates its one positional argument and returns one of its elements when given one. Each
# result feeds its own consumer, which uses it in its own body.


def scale_candidate(c):
    assert c.shape == (3,) and c.dtype == tf.float32
    return c * 2.0


def scale_listed(c):
    assert c.shape == (3,) and c.dtype == tf.float32
    return c * 2.0


def scale_element(e):
    assert e.shape == () and e.dtype == tf.float32
    return e * 2.0


def candidate_args(a, b):
    return scale_candidate(max(a, b, key=lambda t: float(tf.reduce_sum(t))))


def candidate_list(a, b):
    return scale_listed(max([a, b], key=lambda t: float(tf.reduce_sum(t))))


def element_param(y):
    return scale_element(max(y))


candidate_args(tf.ones([3]), tf.zeros([3]))
candidate_list(tf.ones([3]), tf.zeros([3]))
element_param(tf.constant([1.0, 3.0, 2.0]))
