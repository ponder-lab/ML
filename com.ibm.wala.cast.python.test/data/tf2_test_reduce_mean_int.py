import tensorflow as tf

# The mean of an integer tensor keeps the input's dtype and truncates (wala/ML#1556).


def f(x):
    pass


a = tf.constant([[1, 2], [3, 4]])
r = tf.reduce_mean(a)
assert r.dtype == tf.int32
assert r.shape == ()
assert r.numpy() == 2
f(r)
