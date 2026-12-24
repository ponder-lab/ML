import tensorflow as tf

# The mean of an `int64` tensor along an axis keeps `int64` (wala/ML#1556).


def f(x):
    pass


a = tf.constant([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=tf.int64)
r = tf.reduce_mean(a, axis=0)
assert r.dtype == tf.int64
assert r.shape == (4,)
f(r)
