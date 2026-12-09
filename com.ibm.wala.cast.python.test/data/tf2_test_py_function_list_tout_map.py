# A dataset mapped through a `tf.py_function` with a list `Tout` and batched has an element of one tensor per entry (wala/ML#1436).
import tensorflow as tf


def consume(a):
    assert a.dtype == tf.int32


def encode(s, t):
    return [len(s.numpy())], [len(t.numpy())]


pairs = tf.data.Dataset.from_tensor_slices((["ab", "c"], ["d", "ef"]))
pairs = pairs.map(lambda s, t: tf.py_function(encode, [s, t], [tf.int32, tf.int32]))
for a, b in pairs.batch(2):
    consume(a)
